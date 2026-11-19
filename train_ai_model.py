"""
AI-Generated Image Detector — EfficientNet-B0 Binary Classifier Training
========================================================================
Binary Classes:
  Class 0: REAL / AUTHENTIC
  Class 1: AI-GENERATED

Dataset:
  data/ai_data/
    train/
      real/ (Class 0)
      ai/   (Class 1)
    val/
      real/ (Class 0)
      ai/   (Class 1)

Saves checkpoint to:
  models/ai_generated_image_detector.pth
"""
from __future__ import annotations

import argparse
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
DATA_DIR = BASE_DIR / "data" / "ai_data"
MODELS_DIR = BASE_DIR / "models"

CLASS_TO_IDX = {"real": 0, "ai": 1}
IDX_TO_CLASS = {0: "real", 1: "ai"}


class AIGeneratedDataset(Dataset):
    """
    Dataset strictly enforcing:
      Class 0: REAL
      Class 1: AI-GENERATED
    """

    def __init__(self, root_dir: Path, transform: transforms.Compose | None = None) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        real_dir = self.root_dir / "real"
        ai_dir = self.root_dir / "ai"
        valid_exts = {".jpg", ".jpeg", ".png", ".webp"}

        if real_dir.is_dir():
            for p in sorted(real_dir.iterdir()):
                if p.suffix.lower() in valid_exts:
                    self.samples.append((p, 0))  # Class 0: Real

        if ai_dir.is_dir():
            for p in sorted(ai_dir.iterdir()):
                if p.suffix.lower() in valid_exts:
                    self.samples.append((p, 1))  # Class 1: AI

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


