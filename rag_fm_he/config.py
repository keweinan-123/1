import argparse


def get_default_config():
    parser = argparse.ArgumentParser(description="Configuration for RAG-FM-H&E")

    # model config
    parser.add_argument("--embed_dim", type=int, default=768)
    parser.add_argument("--latent_channels", type=int, default=4)
    parser.add_argument("--latent_size_h", type=int, default=16)
    parser.add_argument("--latent_size_w", type=int, default=16)
    parser.add_argument("--global_cond_dim", type=int, default=768)
    parser.add_argument("--spatial_cond_dim", type=int, default=768)
    parser.add_argument("--num_layers", type=int, default=12)
    parser.add_argument("--num_heads", type=int, default=8)

    # training
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--lambda_recon", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=0.5)
    # training control
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--save_best", action="store_true")
    parser.add_argument("--max_steps", type=int, default=-1, help="Stop training after max_steps iterations (debugging)")
    parser.add_argument("--image_size", type=int, default=256, help="Input image size for training and preprocessing")
    parser.add_argument("--use_amp", action="store_true", help="Enable AMP mixed-precision training")
    parser.add_argument("--scheduler", type=str, default="cosine", help="type of LR scheduler: none|step|cosine")
    parser.add_argument("--step_lr_step", type=int, default=1000)
    parser.add_argument("--step_lr_gamma", type=float, default=0.1)
    parser.add_argument("--early_stop_patience", type=int, default=5)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--ddp", action="store_true", help="Use DistributedDataParallel training")
    # run & logging
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/checkpoint.pth")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--log_dir", type=str, default="./logs")
    parser.add_argument("--use_wandb", action="store_true")

    # paths
    parser.add_argument("--virchow2_model", type=str, default="paige-ai/Virchow2")
    parser.add_argument("--feature_extractor_name", type=str, default="paige-ai/Virchow2")
    parser.add_argument("--scgpt_model", type=str, default="nateraw/scGPT")
    parser.add_argument("--dataset_root", type=str, default="/data/HE-GENE")
    parser.add_argument("--index_path", type=str, default="./index/faiss.index")
    parser.add_argument("--latent_cache", type=str, default="./latent_cache/")

    return parser
