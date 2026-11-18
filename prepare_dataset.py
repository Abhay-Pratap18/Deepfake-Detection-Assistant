"""
Dataset Acquisition & Preparation Script
Deepfake Detection Assistant
=======================================
Downloads genuine real and face-swapped face crops from the 
DeepGuard Deepfake Dataset (Sowaiba01/Deepfake) on HuggingFace Hub.

Populates:
data/
  train/
    real/
    fake/
  val/
    real/
    fake/
"""
from __future__ import annotations

import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

TRAIN_REAL = DATA_DIR / "train" / "real"
TRAIN_FAKE = DATA_DIR / "train" / "fake"
VAL_REAL = DATA_DIR / "val" / "real"
VAL_FAKE = DATA_DIR / "val" / "fake"

HF_BASE_URL = "https://huggingface.co/datasets/Sowaiba01/Deepfake/resolve/main"


def ensure_dirs():
    for d in [TRAIN_REAL, TRAIN_FAKE, VAL_REAL, VAL_FAKE]:
        d.mkdir(parents=True, exist_ok=True)


