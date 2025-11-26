import torch
import torch.nn.functional as F
import numpy as np


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-10):
    norm = torch.norm(x, p=2, dim=dim, keepdim=True).clamp_min(eps)
    return x / norm


def to_numpy(x: torch.Tensor):
    return x.detach().cpu().numpy()


def exists(x):
    return x is not None


def default(val, d):
    return val if exists(val) else d
