import torch
from rag_fm_he.models.flow_dit import GeneConditionedDiT


def test_flow_forward_shape():
    model = GeneConditionedDiT(latent_channels=4, latent_size=(8, 8))
    z = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    c_global = torch.randn(2, 768)
    c_spatial = torch.randn(2, 16, 768)
    v = model(z, t, c_global, c_spatial)
    assert v.shape == z.shape
