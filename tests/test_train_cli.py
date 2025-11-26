import tempfile
import os
import torch
from PIL import Image
import numpy as np
from rag_fm_he.config import get_default_config
from rag_fm_he.training.train_align import train_align
from rag_fm_he.training.train_flow import train_flow


def create_small_dataset(root):
    images_dir = os.path.join(root, 'images'); os.makedirs(images_dir, exist_ok=True)
    genes_dir = os.path.join(root, 'genes'); os.makedirs(genes_dir, exist_ok=True)
    arr = (np.random.rand(256, 256, 3) * 255).astype('uint8')
    Image = Image = __import__('PIL').Image
    Image.fromarray(arr).save(os.path.join(images_dir, 'sample_0.png'))
    torch.save({'gene_expr': torch.randn(10, 50), 'coords': torch.rand(10,2)}, os.path.join(genes_dir, 'sample_0.pt'))


def test_train_align_and_flow(tmp_path):
    root = str(tmp_path)
    create_small_dataset(root)
    cfg = get_default_config().parse_args([])
    cfg.dataset_root = root
    cfg.epochs = 1
    cfg.batch_size = 1
    cfg.feature_extractor_name = None
    cfg.log_dir = os.path.join(root, 'logs')
    cfg.checkpoint = os.path.join(root, 'checkpoint_align.pth')
    cfg.max_steps = 1
    cfg.image_size = 64
    train_align(cfg)
    # Now test flow training
    cfg2 = get_default_config().parse_args([])
    cfg2.dataset_root = root
    cfg2.epochs = 1
    cfg2.batch_size = 1
    cfg2.feature_extractor_name = None
    cfg2.log_dir = os.path.join(root, 'logs2')
    cfg2.checkpoint = os.path.join(root, 'checkpoint_flow.pth')
    cfg2.max_steps = 1
    cfg2.image_size = 64
    train_flow(cfg2)
