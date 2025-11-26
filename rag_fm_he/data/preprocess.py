import os
from typing import Optional
import numpy as np
import torch
try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x: x
from .dataset import HEPatchGeneDataset
from rag_fm_he.models.vae_latent import HEVAE
from rag_fm_he.models.image_encoder import ImageEncoder
from rag_fm_he.retrieval.index import ImageRetrievalIndex


def build_latent_cache(dataset_root: str,
                       checkpoint_dir: str = "./checkpoints",
                       vae_ckpt: Optional[str] = None,
                       img_enc_ckpt: Optional[str] = None,
                       feature_extractor_name: Optional[str] = None,
                       embed_dim: int = 768,
                       latent_channels: int = 4,
                       save_index: bool = True,
                       device: str = "cpu"):
    os.makedirs(checkpoint_dir, exist_ok=True)
    dataset = HEPatchGeneDataset(dataset_root, feature_extractor_name=feature_extractor_name)
    device = torch.device(device)

    # models
    vae = HEVAE(latent_channels=latent_channels).to(device)
    ie = ImageEncoder().to(device)
    if vae_ckpt and os.path.exists(vae_ckpt):
        vae.load_state_dict(torch.load(vae_ckpt, map_location=device))
    if img_enc_ckpt and os.path.exists(img_enc_ckpt):
        ie.load_state_dict(torch.load(img_enc_ckpt, map_location=device))

    index = ImageRetrievalIndex(dim=embed_dim)
    emb_list = []
    ids = []
    os.makedirs(os.path.join(checkpoint_dir, 'latents'), exist_ok=True)
    for sample in tqdm(dataset):
        img = sample["he_image"].unsqueeze(0).to(device)
        e_img = ie(img).squeeze(0).detach().cpu().numpy()
        z = vae.encode(img).squeeze(0).detach().cpu().numpy()
        sid = sample["sample_id"]
        ids.append(sid)
        emb_list.append(e_img)
        np.save(os.path.join(checkpoint_dir, "latents", f"{sid}.npy"), z)

    if len(emb_list) > 0:
        emb_arr = np.stack(emb_list, axis=0).astype(np.float32)
        index.add(emb_arr, ids)
        if save_index:
            index.save(os.path.join(checkpoint_dir, "faiss.index"))

    return index


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--feature_extractor_name", type=str, default=None)
    args = parser.parse_args()
    build_latent_cache(args.dataset_root, args.checkpoint_dir, feature_extractor_name=args.feature_extractor_name)
