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
from rag_fm_he.data.dataset import HEPatchGeneDataset
from rag_fm_he.data.collate import hf_collate_fn
from rag_fm_he.utils import to_numpy
from rag_fm_he.models.image_encoder import ImageEncoder
from rag_fm_he.models.gene_encoder import GeneEncoder
from rag_fm_he.models.aligner_clip import CLIPAligner, clip_contrastive_loss
from rag_fm_he.models.vae_latent import HEVAE
from rag_fm_he.retrieval.index import ImageRetrievalIndex


def train_align(cfg):
    # load HF feature_extractor if available and requested
    feat_extractor = None
    if AutoFeatureExtractor is not None and cfg.feature_extractor_name:
        try:
            feat_extractor = AutoFeatureExtractor.from_pretrained(cfg.feature_extractor_name)
        except Exception:
            feat_extractor = None

    dataset = HEPatchGeneDataset(cfg.dataset_root, image_size=cfg.image_size, feature_extractor_name=cfg.feature_extractor_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # collate function that uses HF feature extractor if loaded
    collate_fn = hf_collate_fn(feat_extractor, device=device)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)

    image_encoder = ImageEncoder(backbone_name=cfg.virchow2_model, embed_dim=cfg.embed_dim)
    gene_encoder = GeneEncoder(scgpt_model_name=cfg.scgpt_model, embed_dim=cfg.embed_dim)
    aligner = CLIPAligner(image_encoder, gene_encoder)

    vae = HEVAE(latent_channels=cfg.latent_channels)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aligner = aligner.to(device)
    vae = vae.to(device)

    opt = torch.optim.Adam(aligner.parameters(), lr=cfg.lr)
    # LR scheduler
    scheduler = None
    if cfg.scheduler.lower() == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs * (len(loader) if loader is not None else 1))
    elif cfg.scheduler.lower() == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg.step_lr_step, gamma=cfg.step_lr_gamma)

    # retrieval index
    index = ImageRetrievalIndex(dim=cfg.embed_dim)

    # optionally resume from checkpoint
    start_epoch = 0
    if cfg.resume and os.path.exists(cfg.checkpoint):
        state = torch.load(cfg.checkpoint, map_location=device)
        aligner.load_state_dict(state.get("model_state", aligner.state_dict()))
        opt.load_state_dict(state.get("optimizer_state", opt.state_dict()))
        start_epoch = state.get("epoch", 0)
    # logging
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
    # Distributed training support (lightweight)
    if cfg.ddp:
        try:
            import torch.distributed as dist
            dist.init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo')
            from torch.nn.parallel import DistributedDataParallel as DDP
            aligner = DDP(aligner)
        except Exception:
            print('DDP requested but not initialized; continuing without DDP')

    best_loss = float('inf')
    step = 0
    no_improve = 0
    # split for validation
    if cfg.val_split > 0 and len(dataset) > 1:
        n_val = max(1, int(cfg.val_split * len(dataset)))
        n_train = len(dataset) - n_val
        train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val])
        train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn)
    else:
        train_loader = loader
        val_loader = None

    print(f"Starting training aligner for {cfg.epochs} epochs on {len(train_loader)} batches per epoch")
    # setup AMP scaler
    use_amp = cfg.use_amp and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    for epoch in range(start_epoch, start_epoch + cfg.epochs):
        for batch in tqdm(train_loader):
            he_images = batch["he_image"].to(device)
            gene_expr = batch["gene_expr"].to(device)
            batch_device = {"he_image": he_images, "gene_expr": gene_expr, "coords": batch.get("coords", None)}

            e_img, e_gene = aligner(batch_device)
            loss = clip_contrastive_loss(e_img, e_gene, temperature=cfg.temperature)
            opt.zero_grad()
            if use_amp:
                with torch.cuda.amp.autocast(enabled=True):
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
            # logging step
            if writer is not None:
                writer.add_scalar("align_loss", loss.item(), epoch)
            if cfg.use_wandb:
                try:
                    import wandb
                    wandb.log({"align_loss": loss.item(), "epoch": epoch})
                except Exception:
                    pass
            # checkpointing
            if cfg.save_best and loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(aligner.state_dict(), os.path.join("checkpoints", "image_encoder_best.pth"))
            if cfg.use_wandb:
                try:
                    import wandb
                    wandb.log({"align_loss": loss.item(), "epoch": epoch})
                except Exception:
                    pass

        # validation
        if val_loader is not None:
            aligner.eval()
            val_losses = []
            with torch.no_grad():
                for vb in val_loader:
                    he_images = vb["he_image"].to(device)
                    gene_expr = vb["gene_expr"].to(device)
                    bv = {"he_image": he_images, "gene_expr": gene_expr, "coords": vb.get("coords", None)}
                    e_img, e_gene = aligner(bv)
                    vloss = clip_contrastive_loss(e_img, e_gene, temperature=cfg.temperature).item()
                    val_losses.append(vloss)
                v_loss = sum(val_losses) / max(1, len(val_losses))
                if writer is not None:
                    writer.add_scalar("align/val_loss", v_loss, epoch)
                # early stopping
                if cfg.early_stop_patience is not None and v_loss < best_loss:
                    best_loss = v_loss
                    torch.save(aligner.state_dict(), os.path.join("checkpoints", "image_encoder_best.pth"))
                elif cfg.early_stop_patience is not None:
                    # reduce patience metric: this is a simplified early stopping
                    no_improve += 1
                    if no_improve >= cfg.early_stop_patience:
                        print(f"Early stopping after {epoch} epochs")
                        break
            aligner.train()

        # save checkpoint
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(image_encoder.state_dict(), "checkpoints/image_encoder.pth")
        torch.save(gene_encoder.state_dict(), "checkpoints/gene_encoder.pth")
        torch.save({"model_state": aligner.state_dict(), "optimizer_state": opt.state_dict(), "epoch": epoch + 1}, cfg.checkpoint)

    # precompute embeddings and latents for retrieval
    with torch.no_grad():
        dataset_ids = []
        emb_list = []
        lat_list = []
        for sample in dataset:
            # obtain pixel_values using fe
            if feat_extractor is not None and sample.get("he_image_raw") is not None:
                processed = feat_extractor(images=sample["he_image_raw"], return_tensors="pt")
                img = processed["pixel_values"].squeeze(0).to(device)
            else:
                img = sample["he_image"].unsqueeze(0).to(device)
            e_img = image_encoder(img)  # [1, D]
            z = vae.encode(img.to(device))  # [1, C, H_lat, W_lat]
            dataset_ids.append(sample["sample_id"])
            emb_list.append(to_numpy(e_img.squeeze(0)))
            lat_list.append(to_numpy(z.squeeze(0)))

    import numpy as np
    emb_arr = np.stack(emb_list, axis=0)
    index.add(emb_arr, dataset_ids)
    index.save("checkpoints/faiss.index")

    # cache latents
    os.makedirs("checkpoints/latents", exist_ok=True)
    for sid, z in zip(dataset_ids, lat_list):
        np.save(os.path.join("checkpoints/latents", f"{sid}.npy"), z)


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
    train_align(cfg)
