from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from transformers import AutoModel, AutoConfig
except Exception:
    AutoModel = None
    AutoConfig = None
from rag_fm_he.utils import l2_normalize


class PositionalEncoding2D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, coords: Optional[torch.Tensor]):
        # coords: [B, N, 2]
        if coords is None:
            return None
        b, n, _ = coords.shape
        pos = coords
        # simple MLP positional encoding
        pe = pos.unsqueeze(-1)  # [B, N, 2, 1]
        pe = pe.reshape(b, n, 2)
        pe = torch.cat([pe, pe ** 2, torch.sin(pe), torch.cos(pe)], dim=-1)
        # project
        return pe


class GeneEncoder(nn.Module):
    def __init__(self, scgpt_model_name: str = "nateraw/scGPT",
                 embed_dim: int = 768, cell_embed_dim: int = 256,
                 num_transformer_layers: int = 4, num_heads: int = 4):
        super().__init__()
        self.cell_embed_dim = cell_embed_dim
        self.scgpt_model_name = scgpt_model_name
        if AutoModel is not None:
            try:
                self.cell_encoder = AutoModel.from_pretrained(scgpt_model_name)
                cell_hidden = self.cell_encoder.config.hidden_size
                self.use_transformers = True
            except Exception:
                self.use_transformers = False
                # fallback; we'll lazily create linear with correct input dim on first forward
                self.cell_encoder = None
                cell_hidden = cell_embed_dim
        else:
            self.use_transformers = False
            self.cell_encoder = None
            cell_hidden = cell_embed_dim

        # Groupformer (transformer encoder over tokens)
        encoder_layer = nn.TransformerEncoderLayer(d_model=cell_hidden, nhead=num_heads)
        self.groupformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

        # positional MLP for coords
        self.pos_mlp = nn.Sequential(
            nn.Linear(8, cell_hidden),
            nn.ReLU(),
            nn.Linear(cell_hidden, cell_hidden)
        )

        # project to embed_dim
        self.pool_proj = nn.Linear(cell_hidden, embed_dim)
        # if using transformers we need a linear to project gene vector (G) to transformer embedding space
        self.gene_proj = None

    def forward(self, gene_expr: torch.Tensor, coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        gene_expr: [B, N_cells, G]
        coords: [B, N_cells, 2]
        returns: [B, embed_dim]
        """
        B, N, G = gene_expr.shape
        if self.use_transformers and AutoModel is not None:
            # Use scGPT to encode each cell independently
            gene_flat = gene_expr.reshape(B * N, G)
            # scGPT may expect tokenized inputs; here we support basic float vectors by projecting
            with torch.no_grad():
                try:
                    # Ensure we have a projection from gene dim to transformer's embedding size
                    G_in = gene_flat.shape[-1]
                    emb_dim = self.cell_encoder.config.hidden_size
                    if self.gene_proj is None:
                        self.gene_proj = nn.Linear(G_in, emb_dim).to(gene_flat.device)
                    inputs_embeds = self.gene_proj(gene_flat).unsqueeze(1)
                    embeddings = self.cell_encoder(inputs_embeds=inputs_embeds).last_hidden_state.squeeze(1)
                except Exception:
                    # fallback: try directly if model expects raw input
                    embeddings = self.cell_encoder(gene_flat).last_hidden_state
            cell_feats = embeddings.reshape(B, N, -1)
        else:
            # simple MLP encoder; ensure proper input projection exists for gene dim
            G_in = gene_expr.shape[-1]
            if self.cell_encoder is None:
                # create a linear that maps gene dim to desired cell embedding
                self.cell_encoder = nn.Linear(G_in, self.cell_embed_dim).to(gene_expr.device)
            elif isinstance(self.cell_encoder, nn.Linear) and self.cell_encoder.in_features != G_in:
                # recreate to match the input gene dim
                self.cell_encoder = nn.Linear(G_in, self.cell_embed_dim).to(gene_expr.device)
            cell_feats = self.cell_encoder(gene_expr)  # [B, N, cell_embed_dim]

        # optionally add positional encoding from coords
        if coords is not None:
            b, n, _ = coords.shape
            pe = coords
            pe = torch.cat([pe, pe ** 2, torch.sin(pe), torch.cos(pe)], dim=-1)
            pe = self.pos_mlp(pe)
            cell_feats = cell_feats + pe

        # transformer expects [S, N, E]
        x = cell_feats.permute(1, 0, 2)
        x = self.groupformer(x)  # [N, B, E]
        # take first token or mean
        pooled = x.mean(dim=0)  # [B, E]
        out = self.pool_proj(pooled)
        return l2_normalize(out, dim=-1)


if __name__ == "__main__":
    import torch
    m = GeneEncoder()
    ge = torch.randn(2, 50, 100)
    coords = torch.rand(2, 50, 2)
    print(m(ge, coords).shape)
