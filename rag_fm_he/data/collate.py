from typing import Optional, List
import torch


def hf_collate_fn(feature_extractor, device: str = "cpu", pad_gene: bool = True):
    """
    Returns a collate function suitable for DataLoader that applies a HF feature extractor
    to a batch of raw PIL images or tensors. It also pads gene expressions to max length in the batch.

    feature_extractor: HF AutoFeatureExtractor or None
    device: target device for pixel_values tensors
    """

    def collate(batch: List[dict]):
        # images: prefer raw PIL image if available, else use tensor
        imgs = [(b.get("he_image_raw") if b.get("he_image_raw") is not None else b.get("he_image")) for b in batch]
        if feature_extractor is not None:
            processed = feature_extractor(images=imgs, return_tensors="pt")
            pixel_values = processed["pixel_values"].to(device)
        else:
            # no HF featured extractor available, collate existing tensors
            # assume images are already tensors of shape [C,H,W]
            import torch
            img_tensors = torch.stack([b["he_image"] for b in batch]).to(device)
            pixel_values = img_tensors

        # gene expr padding
        max_N = max([b["gene_expr"].shape[0] for b in batch])
        G = batch[0]["gene_expr"].shape[1]
        gene_batch = torch.zeros(len(batch), max_N, G, dtype=batch[0]["gene_expr"].dtype)
        coords_batch = None
        if batch[0].get("coords") is not None:
            coords_batch = torch.zeros(len(batch), max_N, 2, dtype=batch[0]["coords"].dtype)
        for i, b in enumerate(batch):
            n = b["gene_expr"].shape[0]
            gene_batch[i, :n] = b["gene_expr"]
            if coords_batch is not None and b.get("coords") is not None:
                coords_batch[i, :n] = b.get("coords")

        return {"he_image": pixel_values, "gene_expr": gene_batch, "coords": coords_batch}

    return collate
