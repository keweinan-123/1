import tempfile
import os
from PIL import Image
import numpy as np
import torch
from rag_fm_he.data.dataset import HEPatchGeneDataset
from rag_fm_he.config import get_default_config


def test_dataset_basic(tmp_path):
    root = tmp_path
    images_dir = os.path.join(root, 'images'); os.makedirs(images_dir, exist_ok=True)
    genes_dir = os.path.join(root, 'genes'); os.makedirs(genes_dir, exist_ok=True)

    arr = (np.random.rand(256, 256, 3) * 255).astype('uint8')
    Image.fromarray(arr).save(os.path.join(images_dir, 'sample_0.png'))
    torch.save({'gene_expr': torch.randn(50, 100), 'coords': torch.rand(50, 2)}, os.path.join(genes_dir, 'sample_0.pt'))

    cfg = get_default_config().parse_args([])
    ds = HEPatchGeneDataset(str(root), feature_extractor_name=cfg.feature_extractor_name)
    assert len(ds) == 1
    sample = ds[0]
    assert 'he_image' in sample
    assert sample['gene_expr'].shape[1] == 100
