import os
from typing import Optional, Dict
import torch
from torch.utils.data import Dataset
try:
    from torchvision import transforms
    from torchvision.transforms import functional as TF
except Exception:
    transforms = None
    TF = None
try:
    from transformers import AutoFeatureExtractor
except Exception:
    AutoFeatureExtractor = None
from PIL import Image
try:
    import torchvision.transforms.functional as TF
    import torchvision.transforms as transforms
except Exception:
    TF = None
    transforms = None
import random


def compat_transform(img, image_size=224):
    if transforms is not None:
        t = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        return t(img)
    else:
        arr = torch.tensor(__import__('numpy').array(img)).permute(2, 0, 1).float() / 255.0
        img2 = Image.fromarray((arr.permute(1,2,0).numpy()*255).astype('uint8'))
        img2 = img2.resize((image_size, image_size))
        arr2 = torch.tensor(__import__('numpy').array(img2)).permute(2, 0, 1).float() / 255.0
        return arr2


class HEPatchGeneDataset(Dataset):
    """
    Minimal dataset class that provides pairs of H&E image patches and gene expression arrays.
    For demo purposes, this class expects folder structure:
    dataset_root/
        images/ -> PNG/JPG files with sample_id as filename
        genes/ -> torch files containing dict with keys: "gene_expr", "coords"

    Each image file and gene file must share the same sample_id.
    """

    def __init__(self, dataset_root: str, image_size: int = 256, transform=None, feature_extractor_name: Optional[str] = None):
        self.dataset_root = dataset_root
        self.image_dir = os.path.join(dataset_root, "images")
        self.gene_dir = os.path.join(dataset_root, "genes")
        os.makedirs(self.image_dir, exist_ok=True)
        os.makedirs(self.gene_dir, exist_ok=True)

        self.ids = [f.split(".")[0] for f in os.listdir(self.image_dir) if f[0] != "."]
        if transform is not None:
            self.transform = transform
        else:
            if transforms is not None:
                self.transform = transforms.Compose([
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                ])
            else:
                # fallback simple transform using PIL and numpy
                def simple_transform(img):
                    img = img.resize((image_size, image_size))
                    arr = torch.tensor(__import__('numpy').array(img)).permute(2, 0, 1).float() / 255.0
                    return arr
                self.transform = simple_transform

        # compat transform for training fallback
        def compat_transform(img):
            if transforms is not None:
                t = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                ])
                return t(img)
            else:
                arr = torch.tensor(__import__('numpy').array(img)).permute(2, 0, 1).float() / 255.0
                from PIL import Image
                img2 = Image.fromarray((arr.permute(1,2,0).numpy()*255).astype('uint8'))
                return simple_transform(img2)

        self.compat_transform = compat_transform
        self.feature_extractor = None
        if feature_extractor_name is not None and AutoFeatureExtractor is not None:
            try:
                self.feature_extractor = AutoFeatureExtractor.from_pretrained(feature_extractor_name)
            except Exception:
                self.feature_extractor = None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sample_id = self.ids[idx]
        img_path = os.path.join(self.image_dir, f"{sample_id}.png")
        gene_path = os.path.join(self.gene_dir, f"{sample_id}.pt")

        # load image from disk if available
        if os.path.exists(img_path):
            try:
                raw_img = Image.open(img_path).convert("RGB")
            except Exception:
                raw_img = transforms.functional.to_pil_image(torch.rand(3, 256, 256))
        else:
            raw_img = transforms.functional.to_pil_image(torch.rand(3, 256, 256))

        if self.feature_extractor is not None:
            processed = self.feature_extractor(images=raw_img, return_tensors="pt")
            pixel_values = processed.get("pixel_values")
            if pixel_values is not None:
                image = pixel_values.squeeze(0)
            else:
                image = self.transform(raw_img)
        else:
            image = self.transform(raw_img)

        # load gene expr
        if os.path.exists(gene_path):
            data = torch.load(gene_path)
            gene_expr = data.get("gene_expr")
            coords = data.get("coords", None)
        else:
            # generate dummy data for compatibility
            N_cells = random.randint(10, 100)
            G = 100
            gene_expr = torch.randn(N_cells, G)
            coords = torch.rand(N_cells, 2)

        return {
            "he_image": image.float(),  # [3, H, W]
            "he_image_raw": raw_img,  # store raw PIL image for later preprocessing
            "gene_expr": gene_expr.float(),  # [N_cells, G]
            "coords": coords.float() if coords is not None else None,
            "sample_id": sample_id,
        }