from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LEGACY_MODEL_DIR = BASE_DIR / "model"

# Strictly enforce Class 0 = REAL, Class 1 = FAKE
CLASS_TO_IDX = {"real": 0, "fake": 1}
IDX_TO_CLASS = {0: "real", 1: "fake"}


class RealFakeFaceDataset(Dataset):
    """
    Dataset loader strictly enforcing:
      Class 0: REAL
      Class 1: FAKE
    """

    def __init__(self, root_dir: Path, transform: transforms.Compose | None = None) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        self.class_to_idx = CLASS_TO_IDX

        real_dir = self.root_dir / "real"
        fake_dir = self.root_dir / "fake"

        valid_exts = {".jpg", ".jpeg", ".png", ".webp"}

        if real_dir.is_dir():
            for p in sorted(real_dir.iterdir()):
                if p.suffix.lower() in valid_exts:
                    self.samples.append((p, 0))  # Class 0 = REAL

        if fake_dir.is_dir():
            for p in sorted(fake_dir.iterdir()):
                if p.suffix.lower() in valid_exts:
                    self.samples.append((p, 1))  # Class 1 = FAKE

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            tensor = self.transform(image)
        else:
            tensor = transforms.ToTensor()(image)
        return tensor, label


