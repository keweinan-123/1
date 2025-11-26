# RAG-FM-H&E

This repository contains a prototype codebase for Retrieval-Augmented Conditional Flow Matching (RAG-FM) to generate H&E image patches from transcriptomic data.

Structure:

- rag_fm_he/
  - data/
  - models/
  - retrieval/
  - training/
  - inference/

Key files:
- `models/image_encoder.py` - Virchow2-based image encoder wrapper
- `models/gene_encoder.py` - scGPT-based gene encoder + Groupformer
- `models/aligner_clip.py` - CLIP-like aligner and contrastive loss
- `models/vae_latent.py` - a small VAE for H&E latent space
- `models/flow_dit.py` - DiT-style transformer for flow matching
- `retrieval/index.py` - FAISS-based retrieval index
- `training/train_align.py` - CLIP alignment training and index building
- `training/train_flow.py` - Flow Matching training loop
- `inference/generate.py` - Generation script using trained components

Usage:

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Prepare dataset:

Place images and gene tensors under dataset root:
```
dataset_root/
  images/<sample_id>.png
  genes/<sample_id>.pt
```

`genes/*.pt` should be a dict with keys `gene_expr` and optional `coords`.

Feature extractor / transforms:
- The `HEPatchGeneDataset` supports Hugging Face `AutoFeatureExtractor` to produce `pixel_values` matching the ViT/Virchow2 training preprocessing. If you use a Hugging Face backbone, set `--feature_extractor_name` to the same model (default: `paige-ai/Virchow2`).
- If `transformers` is not installed, the dataset will fall back to torchvision transforms or a simple PIL resize + to-tensor conversion.

3. Train alignment (example):

```bash
python -m rag_fm_he.training.train_align
```

4. Train flow model:

```bash
python -m rag_fm_he.training.train_flow
```

5. Generate an H&E patch from a new gene expression using the inference script or the function `generate_he_from_gene`.

Preprocessing and latent cache (recommended):
Use `rag_fm_he.data.preprocess.build_latent_cache` to preprocess all images and create a latent cache + retrieval index. Example CLI:

```bash
python -m rag_fm_he.data.preprocess --dataset_root ./mydata --checkpoint_dir ./checkpoints --feature_extractor_name paige-ai/Virchow2
```

This will create `checkpoints/latents/<sample_id>.npy` and `checkpoints/faiss.index`.

Notes:
- This code provides a modular skeleton and is intended as a reference. Replace placeholder logic with real data loading and proper HF models.
- For faster retrieval, use Faiss on GPU if available. Requirements include `faiss-cpu` by default.
Advanced features:
- Mixed precision (AMP): add `--use_amp` to training scripts to enable mixed-precision training (requires CUDA)
- LR scheduling: choose `--scheduler` among `none|cosine|step` and configure `--step_lr_step` and `--step_lr_gamma` for step LR
- DDP skeleton: `--ddp` enables distributed training initialization (must configure env and use proper launchers). This is a lightweight skeleton and may require extra launcher/strategies for multi-GPU.
- Early stopping: `--early_stop_patience` and `--val_split` control validation and early stopping behavior.

End-to-end demo (HF models):

You can run the small end-to-end demo that attempts to use HF models for preprocessing and encoders; it uses a tiny toy dataset when none is provided. The demo and training scripts default to `paige-ai/Virchow2` and `nateraw/scGPT`, but you can override with CLI flags as shown below.

Run the demo (downloads HF models if needed):
```bash
python -m rag_fm_he.training.demo_end2end --virchow2_model paige-ai/Virchow2 --scgpt_model nateraw/scGPT --epochs 1
```
In CI or on machines where internet is restricted, the demo will attempt to verify model availability and skip/raise if the models are not reachable. The unit test `tests/test_demo_hf_end2end.py` checks for HF availability and will be skipped if the models cannot be downloaded in the test environment.


