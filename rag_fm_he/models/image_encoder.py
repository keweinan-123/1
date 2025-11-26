from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from transformers import AutoImageModel, AutoFeatureExtractor
except Exception:
    AutoImageModel = None
    AutoFeatureExtractor = None
from . import __name__
from rag_fm_he.utils import l2_normalize


class ImageEncoder(nn.Module):
    def __init__(self, backbone_name: str = "paige-ai/Virchow2",
                 embed_dim: int = 768, use_cls: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        self.feature_extractor = None
        if AutoImageModel is not None:
            try:
                self.backbone = AutoImageModel.from_pretrained(backbone_name)
            except Exception:
                self.backbone = None
        else:
            self.backbone = None

        if getattr(self, "backbone", None) is None:
            # fallback to ViTModel if transformers available
            try:
                from transformers import ViTModel, ViTFeatureExtractor
                self.backbone = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
                try:
                    self.feature_extractor = ViTFeatureExtractor.from_pretrained("google/vit-base-patch16-224-in21k")
                except Exception:
                    self.feature_extractor = None
            except Exception:
                self.backbone = None

        # dimension of backbone hidden states
        try:
            hidden_size = self.backbone.config.hidden_size
        except Exception:
            hidden_size = embed_dim

        self.use_cls = use_cls
        self.proj = nn.Linear(hidden_size, embed_dim)
        # try loading a default AutoFeatureExtractor if available
        if getattr(self, "feature_extractor", None) is None and AutoFeatureExtractor is not None:
            try:
                self.feature_extractor = AutoFeatureExtractor.from_pretrained(backbone_name)
            except Exception:
                self.feature_extractor = None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images expected shape: [B, 3, H, W] range [0, 1]
        if getattr(self, "backbone", None) is None:
            # fallback: simple global avg pool from resized features; expand to expected hidden size
            B = images.shape[0]
            img_contig = images.contiguous()
            feat = img_contig.view(B, -1).mean(dim=1, keepdim=True)
            # expand to shape [B, hidden_size]
            hidden_size = self.proj.in_features
            feat = feat.repeat(1, hidden_size)
            proj = self.proj(feat)
            return l2_normalize(proj, dim=-1)
        # prepare pixel_values using feature extractor if present
        pixel_values = images
        if getattr(self, "feature_extractor", None) is not None:
            if not isinstance(images, torch.Tensor):
                processed = self.feature_extractor(images=images, return_tensors="pt")
                pixel_values = processed["pixel_values"].to(next(self.parameters()).device)
            else:
                pv = images
                if pv.dtype != torch.float32:
                    pv = pv.float() / 255.0
                pixel_values = pv
        out = self.backbone(pixel_values=pixel_values)
        # Many transformer backbones return last_hidden_state and pooled_output
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            feat = out.pooler_output
        elif hasattr(out, "last_hidden_state"):
            # use CLS token (assumed first token)
            feat = out.last_hidden_state[:, 0]
        else:
            # fallback: global avg pool on patch tokens
            feat = out.mean(dim=1)

        proj = self.proj(feat)
        return l2_normalize(proj, dim=-1)


if __name__ == "__main__":
    m = ImageEncoder()
    x = torch.randn(2, 3, 224, 224)
    print(m(x).shape)
