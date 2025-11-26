from typing import Optional, Dict, Any
import torch
from rag_fm_he.models.gene_encoder import GeneEncoder
from rag_fm_he.models.image_encoder import ImageEncoder
from rag_fm_he.models.vae_latent import HEVAE
from rag_fm_he.models.flow_dit import GeneConditionedDiT, extract_spatial_condition
from rag_fm_he.retrieval.index import ImageRetrievalIndex
import numpy as np


def generate_he_from_gene(x_gene: torch.Tensor,
                          coords: Optional[torch.Tensor],
                          gene_encoder: GeneEncoder,
                          image_encoder: ImageEncoder,
                          vae: HEVAE,
                          flow_model: GeneConditionedDiT,
                          retrieval_index: ImageRetrievalIndex,
                          retrieval_db: Dict[str, Any],
                          num_steps: int = 32,
                          alpha: float = 0.5) -> torch.Tensor:
    device = next(flow_model.parameters()).device
    x_gene = x_gene.to(device)
    if coords is not None:
        coords = coords.to(device)

    e_gene = gene_encoder(x_gene, coords)
    e_gene = e_gene / e_gene.norm(p=2, dim=-1, keepdim=True)

    # query retrieval index
    q = e_gene.detach().cpu().numpy()
    D, ids = retrieval_index.search(q, k=1)
    sid = ids[0][0]

    # load retrieved image
    # if retrieval_db maps ids -> image tensor or path
    retrieved = retrieval_db.get(sid, None)
    if isinstance(retrieved, torch.Tensor):
        I_retr = retrieved
    else:
        # fallback: random image tensor
        I_retr = torch.rand(1, 3, 224, 224, device=device)

    # extract spatial condition
    with torch.no_grad():
        c_spatial = extract_spatial_condition(image_encoder, I_retr)

    z_retr = vae.encode(I_retr.to(device))
    eps = torch.randn_like(z_retr)
    z0 = alpha * z_retr + (1 - alpha) * eps

    z = z0
    for step in range(num_steps):
        t = torch.tensor([step / num_steps], device=device).repeat(z.shape[0])
        v_hat = flow_model(z, t, e_gene, c_spatial)
        z = z + (1.0 / num_steps) * v_hat

    he_out = vae.decode(z)
    he_out = he_out.clamp(0.0, 1.0)
    return he_out


if __name__ == "__main__":
    import torch
    from rag_fm_he.retrieval.index import ImageRetrievalIndex

    # quick test
    ge = GeneEncoder()
    ie = ImageEncoder()
    vae = HEVAE()
    flow = GeneConditionedDiT(latent_channels=4, latent_size=(16, 16))
    idx = ImageRetrievalIndex(dim=768)
    idx.add(np.random.randn(1, 768).astype(np.float32), ["sample_0"]) 
    rdb = {"sample_0": torch.rand(1, 3, 224, 224)}

    x_gene = torch.randn(1, 50, 100)
    coords = torch.rand(1, 50, 2)
    out = generate_he_from_gene(x_gene, coords, ge, ie, vae, flow, idx, rdb, num_steps=4)
    print(out.shape)