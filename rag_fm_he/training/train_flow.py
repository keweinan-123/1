import os
import torch
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x: x

from rag_fm_he.config import get_default_config
try:
    from transformers import AutoFeatureExtractor
except Exception:
    AutoFeatureExtractor = None
try:
    from transformers import AutoFeatureExtractor
except Exception:
    AutoFeatureExtractor = None
from rag_fm_he.data.dataset import HEPatchGeneDataset
from rag_fm_he.data.collate import hf_collate_fn
from rag_fm_he.models.image_encoder import ImageEncoder
from rag_fm_he.models.gene_encoder import GeneEncoder
from rag_fm_he.models.vae_latent import HEVAE
from rag_fm_he.models.flow_dit import GeneConditionedDiT, extract_spatial_condition
from rag_fm_he.retrieval.index import ImageRetrievalIndex
import numpy as np
import torch.nn.functional as F


def train_flow(cfg):
    feat_extractor = None
    if AutoFeatureExtractor is not None and cfg.feature_extractor_name:
        try:
            feat_extractor = AutoFeatureExtractor.from_pretrained(cfg.feature_extractor_name)
        except Exception:
            feat_extractor = None
    dataset = HEPatchGeneDataset(cfg.dataset_root, image_size=cfg.image_size, feature_extractor_name=cfg.feature_extractor_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    collate_fn = hf_collate_fn(feat_extractor, device=device)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=lambda x: collate(x))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load encoders and vae
    image_encoder = ImageEncoder(backbone_name=cfg.virchow2_model, embed_dim=cfg.embed_dim).to(device)
    gene_encoder = GeneEncoder(scgpt_model_name=cfg.scgpt_model, embed_dim=cfg.embed_dim).to(device)
    vae = HEVAE(latent_channels=cfg.latent_channels).to(device)

    # load retrieval index
    index = ImageRetrievalIndex(dim=cfg.embed_dim)
    try:
        index.load("checkpoints/faiss.index")
    except Exception:
        pass

    flow_model = GeneConditionedDiT(latent_channels=cfg.latent_channels,
                                    latent_size=(cfg.latent_size_h, cfg.latent_size_w),
                                    global_cond_dim=cfg.global_cond_dim,
                                    spatial_cond_dim=cfg.spatial_cond_dim,
                                    num_layers=cfg.num_layers,
                                    num_heads=cfg.num_heads).to(device)

    opt = torch.optim.Adam(flow_model.parameters(), lr=cfg.lr)
    # LR scheduler
    scheduler = None
    if cfg.scheduler.lower() == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs * (len(loader) if loader is not None else 1))
    elif cfg.scheduler.lower() == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg.step_lr_step, gamma=cfg.step_lr_gamma)

    # resume and logging
    start_epoch = 0
    if cfg.resume and os.path.exists(cfg.checkpoint):
        st = torch.load(cfg.checkpoint, map_location=device)
        flow_model.load_state_dict(st.get("model_state", flow_model.state_dict()))
        opt.load_state_dict(st.get("optimizer_state", opt.state_dict()))
        start_epoch = st.get("epoch", 0)
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(cfg.log_dir)
    except Exception:
        writer = None
    if cfg.use_wandb:
        try:
            import wandb
            wandb.init(project="rag-fm-he")
        except Exception:
            pass
    # Distributed Data Parallel support
    if cfg.ddp:
        try:
            import torch.distributed as dist
            dist.init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo')
            from torch.nn.parallel import DistributedDataParallel as DDP
            flow_model = DDP(flow_model)
        except Exception:
            print('DDP requested but not initialized; continuing without DDP')

    best_loss = float('inf')
    no_improve = 0
    step = 0
    # setup AMP scaler
    use_amp = cfg.use_amp and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    # dataset split for val
    if cfg.val_split > 0 and len(dataset) > 1:
        n_val = max(1, int(cfg.val_split * len(dataset)))
        n_train = len(dataset) - n_val
        train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val])
        train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn)
    else:
        train_loader = loader
        val_loader = None

    for epoch in range(start_epoch, start_epoch + cfg.epochs):
        for batch in tqdm(loader):
            he_images = batch["he_image"].to(device)
            gene_expr = batch["gene_expr"].to(device)

            # global gene condition
            e_gene = gene_encoder(gene_expr, batch.get("coords", None).to(device))
            c_global = e_gene

            # retrieve nearest image(s) using gene
            with torch.no_grad():
                q = c_global.cpu().numpy()
                D, ids = index.search(q, k=1)

            # load retrieved latents
            z_retr_list = []
            for idl in ids:
                sid = idl[0]
                lat_path = os.path.join("checkpoints/latents", f"{sid}.npy")
                if os.path.exists(lat_path):
                    z_retr_list.append(torch.from_numpy(np.load(lat_path)))
                else:
                    # fallback noise
                    z_retr_list.append(torch.randn(cfg.latent_channels, cfg.latent_size_h, cfg.latent_size_w))

            z_retr = torch.stack(z_retr_list, dim=0).to(device)

            # spatial cond from retrieved images (use dataset image paths)
            he_retr_images = []
            for idl in ids:
                sid = idl[0]
                # attempt to load image from dataset
                img_path = os.path.join(cfg.dataset_root, "images", f"{sid}.png")
                if os.path.exists(img_path):
                    try:
                        from PIL import Image
                        pil_img = Image.open(img_path).convert("RGB")
                    except Exception:
                        pil_img = None
                else:
                    pil_img = None
                if pil_img is None:
                    he_retr_images.append(torch.rand(3, 224, 224))
                else:
                    # if feat_extractor is present, use it to convert to pixel_values
                    if feat_extractor is not None:
                        processed = feat_extractor(images=pil_img, return_tensors="pt")
                        pv = processed["pixel_values"].squeeze(0)
                        he_retr_images.append(pv)
                    else:
                        # fallback to torchvision transforms if available
                        from rag_fm_he.data.dataset import compat_transform
                        he_retr_images.append(compat_transform(pil_img))
            he_retr_images = torch.stack(he_retr_images, dim=0).to(device)
            c_spatial = extract_spatial_condition(image_encoder, he_retr_images)

            z1 = vae.encode(he_images)

            # ensure retrieved latents match z1 shape
            if z_retr.shape != z1.shape:
                # resize z_retr to z1 via interpolation
                z_retr = torch.nn.functional.interpolate(z_retr, size=z1.shape[-2:], mode='bilinear', align_corners=False)

            # z0: mix of retrieved latent and noise
            eps = torch.randn_like(z1)
            alpha = cfg.alpha
            z0 = alpha * z_retr + (1 - alpha) * eps

            # sample random t
            t = torch.rand(he_images.shape[0], device=device)
            z_t = (1.0 - t)[:, None, None, None] * z0 + t[:, None, None, None] * z1
            v_target = (z1 - z0).detach()

            v_hat = flow_model(z_t, t, c_global, c_spatial)
            fm_loss = ((v_hat - v_target) ** 2).mean()

            # optional recon
            z1_pred = z0 + v_hat
            he_recon = vae.decode(z1_pred)
            recon_loss = F.l1_loss(he_recon, he_images)
            loss = fm_loss + cfg.lambda_recon * recon_loss

            opt.zero_grad()
            if use_amp:
                with torch.cuda.amp.autocast(enabled=True):
                    fm_loss_val = fm_loss
                    recon_loss_val = recon_loss
                    loss_val = loss
                scaler.scale(loss_val).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            if scheduler is not None:
                scheduler.step()
            step += 1
            if cfg.max_steps > 0 and step >= cfg.max_steps:
                break
            if writer is not None:
                writer.add_scalar("flow/fm_loss", fm_loss.item(), epoch)
                writer.add_scalar("flow/recon_loss", recon_loss.item(), epoch)
            if cfg.use_wandb:
                try:
                    import wandb
                    wandb.log({"flow_fm_loss": fm_loss.item(), "flow_recon_loss": recon_loss.item(), "epoch": epoch})
                except Exception:
                    pass
            if cfg.save_best and loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(flow_model.state_dict(), os.path.join("checkpoints", "flow_model_best.pth"))
            if writer is not None:
                writer.add_scalar("flow/fm_loss", fm_loss.item(), epoch)
                writer.add_scalar("flow/recon_loss", recon_loss.item(), epoch)

        # validation
        # (we can add a validation step using valset in future)
        if cfg.val_split > 0:
            # TODO: implement validation set for flow
            pass

            # validation
            if val_loader is not None:
                flow_model.eval()
                fm_vals = []
                recon_vals = []
                with torch.no_grad():
                    for vb in val_loader:
                        he_images = vb["he_image"].to(device)
                        gene_expr = vb["gene_expr"].to(device)
                        e_gene = gene_encoder(gene_expr, vb.get("coords", None))
                        # same retrieval as training
                        q = e_gene.cpu().numpy()
                        D, ids = index.search(q, k=1)
                        # load retrieved latents & images as above
                        z_retr_list = []
                        he_retr_images = []
                        for idl in ids:
                            sid = idl[0]
                            lat_path = os.path.join("checkpoints/latents", f"{sid}.npy")
                            if os.path.exists(lat_path):
                                z_retr_list.append(torch.from_numpy(np.load(lat_path)))
                            else:
                                z_retr_list.append(torch.randn(cfg.latent_channels, cfg.latent_size_h, cfg.latent_size_w))
                            img_path = os.path.join(cfg.dataset_root, "images", f"{sid}.png")
                            if os.path.exists(img_path):
                                try:
                                    from PIL import Image
                                    pil_img = Image.open(img_path).convert("RGB")
                                except Exception:
                                    pil_img = None
                            else:
                                pil_img = None
                            if pil_img is None:
                                he_retr_images.append(torch.rand(3, cfg.image_size, cfg.image_size))
                            else:
                                if feat_extractor is not None:
                                    processed = feat_extractor(images=pil_img, return_tensors="pt")
                                    pv = processed["pixel_values"].squeeze(0)
                                    he_retr_images.append(pv)
                                else:
                                    from rag_fm_he.data.dataset import compat_transform
                                    he_retr_images.append(compat_transform(pil_img, image_size=cfg.image_size))
                        z_retr = torch.stack(z_retr_list, dim=0).to(device)
                        he_retr_images = torch.stack(he_retr_images, dim=0).to(device)
                        c_spatial = extract_spatial_condition(image_encoder, he_retr_images)
                        z1 = vae.encode(he_images)
                        eps = torch.randn_like(z1)
                        z0 = cfg.alpha * z_retr + (1 - cfg.alpha) * eps
                        z_t = (1.0 - vb.get("t", torch.rand(he_images.shape[0], device=device)))[:, None, None, None] * z0 + vb.get("t", torch.rand(he_images.shape[0], device=device))[:, None, None, None] * z1
                        v_target = (z1 - z0).detach()
                        v_hat = flow_model(z_t, vb.get("t", torch.rand(he_images.shape[0], device=device)), e_gene, c_spatial)
                        fm_vals.append(((v_hat - v_target) ** 2).mean().item())
                        z1_pred = z0 + v_hat
                        he_recon = vae.decode(z1_pred)
                        recon_vals.append(torch.nn.functional.l1_loss(he_recon, he_images).item())
                    v_fm = sum(fm_vals) / max(1, len(fm_vals))
                    v_recon = sum(recon_vals) / max(1, len(recon_vals))
                    if writer is not None:
                        writer.add_scalar("flow/val_fm", v_fm, epoch)
                        writer.add_scalar("flow/val_recon", v_recon, epoch)
                    # early stopping on fm loss
                    if cfg.early_stop_patience is not None and v_fm < best_loss:
                        best_loss = v_fm
                    elif cfg.early_stop_patience is not None:
                        no_improve += 1
                        if no_improve >= cfg.early_stop_patience:
                            print(f"Early stopping flow after {epoch} epochs")
                            break
                flow_model.train()

        # save checkpoint
        torch.save({"model_state": flow_model.state_dict(), "optimizer_state": opt.state_dict(), "epoch": epoch + 1}, cfg.checkpoint)

    # save flow model
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(flow_model.state_dict(), "checkpoints/flow_dit.pth")


# simple collate


def collate(batch):
    he_images = torch.stack([b["he_image"] for b in batch])
    # gene lists are ragged -> pad to max
    max_N = max([b["gene_expr"].shape[0] for b in batch])
    G = batch[0]["gene_expr"].shape[1]
    gene_batch = torch.zeros(len(batch), max_N, G)
    coords_batch = torch.zeros(len(batch), max_N, 2)
    for i, b in enumerate(batch):
        n = b["gene_expr"].shape[0]
        gene_batch[i, :n] = b["gene_expr"]
        if b.get("coords") is not None:
            coords_batch[i, :n] = b.get("coords")

    return {"he_image": he_images, "gene_expr": gene_batch, "coords": coords_batch}


if __name__ == "__main__":
    parser = get_default_config()
    cfg = parser.parse_args()
    train_flow(cfg)
