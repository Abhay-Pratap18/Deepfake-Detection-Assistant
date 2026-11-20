from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0

BASE_DIR = Path(__file__).resolve().parent
FACE_SWAP_CHECKPOINT = BASE_DIR / "models" / "deepfake_efficientnet_b0.pth"
LEGACY_CHECKPOINT = BASE_DIR / "model" / "deepfake_efficientnet_b0.pth"


class ModelNotReadyError(RuntimeError):
    """Raised when trained model weights are unavailable."""


class VideoAnalysisError(RuntimeError):
    """Raised when a video cannot be analysed."""


class DeepfakeDetector:
    """
    Frame-sampling deepfake detector using fine-tuned EfficientNet-B0
    with Justified Temporal Consensus Aggregation.

    Pipeline:
    1. Sample frames evenly at `frames_per_second` (up to `max_frames`).
    2. Detect frontal faces with OpenCV Haar Cascade.
    3. Run PyTorch inference on extracted face crops (Class 0: REAL, Class 1: FAKE).
    4. Apply multi-frame consensus aggregation (preventing single-frame outlier misclassification).
    5. Track suspicious timestamps and produce a detailed frame-by-frame timeline.
    """

    def __init__(
        self,
        model_path: Path | str | None = None,
        frames_per_second: float = 1.0,
        max_frames: int = 30,
    ):
        if model_path is not None:
            self.model_path = Path(model_path)
        elif FACE_SWAP_CHECKPOINT.exists():
            self.model_path = FACE_SWAP_CHECKPOINT
        elif LEGACY_CHECKPOINT.exists():
            self.model_path = LEGACY_CHECKPOINT
        else:
            self.model_path = FACE_SWAP_CHECKPOINT

        self.frames_per_second = max(0.2, float(frames_per_second))
        self.max_frames = max(1, int(max_frames))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: torch.nn.Module | None = None
        self.class_to_idx: dict[str, int] = {"real": 0, "fake": 1}
        self.fake_idx: int = 1

        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            ),
        ])

        self.reload_model()

