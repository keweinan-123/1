import torch
from rag_fm_he.models.image_encoder import ImageEncoder


def test_image_encoder_shape():
    enc = ImageEncoder()
    x = torch.rand(2, 3, 224, 224)
    e = enc(x)
    assert e.shape == (2, 768)
    # check L2 normalize
    norms = torch.norm(e, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-3)
