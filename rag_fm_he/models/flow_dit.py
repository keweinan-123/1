from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from einops import rearrange
except Exception:
    rearrange = None


class AdaLayerNorm(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim * 2),
        )

    def forward(self, x, cond):
        # x: [B, N, D]
        x_norm = self.norm(x)
        if cond is None:
            return x_norm
        gamma_beta = self.mlp(cond)  # [B, D*2]
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)
        return x_norm * (1 + gamma) + beta


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, cond_dim):
        super().__init__()
        self.aLN = AdaLayerNorm(dim, cond_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
        self.ffn_norm = AdaLayerNorm(dim, cond_dim)

    def forward(self, x, c_spatial, cond):
        # x: [B, N, D]
        x_ln = self.aLN(x, cond)
        x2, _ = self.self_attn(x_ln, x_ln, x_ln)
        x = x + x2
        if c_spatial is not None:
            x_ln = self.aLN(x, cond)
            x2, _ = self.cross_attn(x_ln, c_spatial, c_spatial)
            x = x + x2
        x = x + self.ffn(self.ffn_norm(x, cond))
        return x


class GeneConditionedDiT(nn.Module):
    def __init__(self,
                 latent_channels: int,
                 latent_size: Tuple[int, int],
                 global_cond_dim: int = 768,
                 spatial_cond_dim: int = 768,
                 num_layers: int = 12,
                 num_heads: int = 8,
                 d_model: int = 256):
        super().__init__()
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.global_cond_dim = global_cond_dim
        self.spatial_cond_dim = spatial_cond_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_model = d_model

        # project latent patches to d_model
        self.to_tokens = nn.Linear(latent_channels, d_model)
        self.from_tokens = nn.Linear(d_model, latent_channels)

        # time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        # global cond to modulate AdaLayerNorm
        self.cond_proj = nn.Linear(global_cond_dim, d_model)

        # positional embeddings for patches
        H, W = latent_size
        self.latent_size = (H, W)
        self.pos_emb = nn.Parameter(torch.randn(1, H * W, d_model))

        # projecting spatial condition tokens
        self.spatial_proj = nn.Linear(spatial_cond_dim, d_model)

        self.blocks = nn.ModuleList([DiTBlock(d_model, num_heads, d_model) for _ in range(num_layers)])

    def forward(self,
                z_t: torch.Tensor,
                t: torch.Tensor,
                c_global: torch.Tensor,
                c_spatial: Optional[torch.Tensor] = None) -> torch.Tensor:
        # z_t: [B, C, H, W]
        B, C, H, W = z_t.shape
        n_p = H * W
        x = z_t.reshape(B, C, n_p).permute(0, 2, 1)  # [B, N, C]
        x = self.to_tokens(x)  # [B, N, d_model]

        # time embedding
        t = t.view(B, 1)
        t_emb = self.time_mlp(t)  # [B, d_model]
        t_emb = t_emb.unsqueeze(1)
        x = x + t_emb

        # add positional embedding; handle mismatch between declared latent_size and true z size
        n_p = H * W
        pos = self.pos_emb
        if pos.shape[1] != n_p:
            # reshape stored pos_emb to [1, d_model, H0, W0]
            H0, W0 = self.latent_size
            pos_r = pos.permute(0, 2, 1).reshape(1, self.d_model, H0, W0)
            pos_r = F.interpolate(pos_r, size=(H, W), mode='bilinear', align_corners=False)
            pos = pos_r.reshape(1, self.d_model, n_p).permute(0, 2, 1)
        x = x + pos

        # prepare cond
        cond = self.cond_proj(c_global) if c_global is not None else None
        # spatial cond tokens
        c_spatial_tokens = None
        if c_spatial is not None:
            # c_spatial [B, N_ctx, D_ctx]
            c_spatial_tokens = self.spatial_proj(c_spatial)

        for blk in self.blocks:
            x = blk(x, c_spatial_tokens, cond)

        x = self.from_tokens(x)  # [B, N, C]
        z_hat = x.permute(0, 2, 1).reshape(B, C, H, W)
        return z_hat


def extract_spatial_condition(image_encoder, images: torch.Tensor, n_ctx: int = 16) -> torch.Tensor:
    """
    Use image encoder's patch tokens as spatial condition if available.
    image_encoder is expected to have a `backbone` that exposes last_hidden_state tokens.
    Return: [B, N_ctx, D_ctx]
    """
    with torch.no_grad():
        if getattr(image_encoder, 'backbone', None) is not None:
            out = image_encoder.backbone(pixel_values=images)
            if hasattr(out, 'last_hidden_state'):
                tokens = out.last_hidden_state  # [B, tokens, D]
                # remove cls token if exists
                if tokens.shape[1] > 1:
                    tokens = tokens[:, 1:, :]
            elif hasattr(out, 'pooler_output'):
                # fallback to pooler output and tile
                tokens = out.pooler_output.unsqueeze(1)
            else:
                tokens = out.mean(dim=1, keepdim=True)
        else:
            # fallback: use global image embedding from image_encoder and tile it to n_ctx tokens
            e_global = image_encoder(images)  # [B, D]
            tokens = e_global.unsqueeze(1).repeat(1, n_ctx, 1)
    return tokens


if __name__ == "__main__":
    import torch
    model = GeneConditionedDiT(latent_channels=4, latent_size=(8, 8))
    z = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    c_global = torch.randn(2, 768)
    c_spatial = torch.randn(2, 16, 768)
    out = model(z, t, c_global, c_spatial)
    print(out.shape)
