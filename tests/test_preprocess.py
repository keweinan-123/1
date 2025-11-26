import tempfile
import os
from PIL import Image
import numpy as np
import torch
from rag_fm_he.data.preprocess import build_latent_cache
from rag_fm_he.config import get_default_config


def test_preprocess(tmp_path):
    root = tmp_path
    images = os.path.join(root, 'images'); os.makedirs(images, exist_ok=True)
    genes = os.path.join(root, 'genes'); os.makedirs(genes, exist_ok=True)
    arr = (np.random.rand(256,256,3)*255).astype('uint8')
    Image.fromarray(arr).save(os.path.join(images, 'sample_0.png'))
    torch.save({'gene_expr': torch.randn(50, 100)}, os.path.join(genes, 'sample_0.pt'))
    ck = os.path.join(root, 'checkpoints')
    os.makedirs(ck, exist_ok=True)
    idx = build_latent_cache(str(root), checkpoint_dir=str(ck), feature_extractor_name=None, device='cpu')
    # check latents saved
    lat_file = os.path.join(ck, 'latents', 'sample_0.npy')
    assert os.path.exists(lat_file)
    assert isinstance(idx, type(idx))
