import argparse
from rag_fm_he.config import get_default_config
from rag_fm_he.training.train_align import train_align
from rag_fm_he.training.train_flow import train_flow
import os
import tempfile
import torch
from PIL import Image
import numpy as np
import torch as _torch


def make_toy_dataset(root, img_size=64):
    images_dir = os.path.join(root, 'images'); os.makedirs(images_dir, exist_ok=True)
    genes_dir = os.path.join(root, 'genes'); os.makedirs(genes_dir, exist_ok=True)
    arr = (np.random.rand(img_size, img_size, 3) * 255).astype('uint8')
    Image.fromarray(arr).save(os.path.join(images_dir, 'sample_0.png'))
    _torch.save({'gene_expr': _torch.randn(10, 50), 'coords': _torch.rand(10,2)}, os.path.join(genes_dir, 'sample_0.pt'))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', type=str, default=None)
    parser.add_argument('--virchow2_model', type=str, default='paige-ai/Virchow2')
    parser.add_argument('--scgpt_model', type=str, default='nateraw/scGPT')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=1)
    if argv is None:
        args = parser.parse_args([])
    else:
        args = parser.parse_args(argv)
    root = args.dataset_root
    if root is None:
        root = tempfile.mkdtemp()
    make_toy_dataset(root, img_size=64)

    # prepare configs
    cfg1 = get_default_config().parse_args([])
    cfg1.dataset_root = root
    cfg1.feature_extractor_name = args.virchow2_model
    cfg1.virchow2_model = args.virchow2_model
    cfg1.scgpt_model = args.scgpt_model
    cfg1.epochs = args.epochs
    cfg1.batch_size = args.batch_size
    cfg1.log_dir = os.path.join(root, 'logs_align')
    cfg1.checkpoint = os.path.join(root, 'align_checkpoint.pth')
    cfg1.image_size = 64
    cfg1.max_steps = 1

    train_align(cfg1)

    cfg2 = get_default_config().parse_args([])
    cfg2.dataset_root = root
    cfg2.feature_extractor_name = args.virchow2_model
    cfg2.virchow2_model = args.virchow2_model
    cfg2.scgpt_model = args.scgpt_model
    cfg2.epochs = args.epochs
    cfg2.batch_size = args.batch_size
    cfg2.log_dir = os.path.join(root, 'logs_flow')
    cfg2.checkpoint = os.path.join(root, 'flow_checkpoint.pth')
    cfg2.image_size = 64
    cfg2.max_steps = 1

    train_flow(cfg2)


if __name__ == '__main__':
    main()
