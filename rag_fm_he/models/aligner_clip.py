import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
from .image_encoder import ImageEncoder
from .gene_encoder import GeneEncoder


class CLIPAligner(nn.Module):
    def __init__(self, image_encoder: ImageEncoder, gene_encoder: GeneEncoder, embed_dim: int = 768):
        super().__init__()
        self.image_encoder = image_encoder
        self.gene_encoder = gene_encoder
        self.embed_dim = embed_dim

    def forward(self, batch) -> Tuple[torch.Tensor, torch.Tensor]:
        e_img = self.image_encoder(batch["he_image"])  # [B, D]
        e_gene = self.gene_encoder(batch["gene_expr"], batch.get("coords", None))  # [B, D]
        return e_img, e_gene


def clip_contrastive_loss(e_img: torch.Tensor, e_gene: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    # e_img, e_gene are L2-normalized
    logits = e_img @ e_gene.T / temperature
    labels = torch.arange(e_img.shape[0], device=e_img.device)
    loss_i2g = F.cross_entropy(logits, labels)
    loss_g2i = F.cross_entropy(logits.T, labels)
    return (loss_i2g + loss_g2i) / 2


if __name__ == "__main__":
    import torch
    from .image_encoder import ImageEncoder
    from .gene_encoder import GeneEncoder

    img_enc = ImageEncoder()
    gene_enc = GeneEncoder()
    m = CLIPAligner(img_enc, gene_enc)
    batch = {
        "he_image": torch.randn(2, 3, 224, 224),
        "gene_expr": torch.randn(2, 50, 100)
    }
    e_img, e_gene = m(batch)
    print(e_img.shape, e_gene.shape)
    print(clip_contrastive_loss(e_img, e_gene))
