"""
Image Deepfake & AI-Generated Detection Module
Deepfake Detection Assistant
===============================================
Dual-Model Multi-Modal Architecture:
1. Model A (Face-Swap Specialist):
   - Fine-tuned EfficientNet-B0 on paired facial manipulation crops.
   - Evaluates facial boundary blending, landmark tampering, and face swaps.
   - Output: face_swap_likelihood (Class 0: Real, Class 1: Fake Face).

2. Model B (General AI-Generated Image Specialist):
   - Fine-tuned EfficientNet-B0 on AI-generated vs Real art & photography.
   - Evaluates global generative diffusion, upsampling, and spectral artifacts.
   - Output: ai_generated_likelihood & authentic_likelihood (Class 0: Real, Class 1: AI).
"""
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
FACE_SWAP_PATH = BASE_DIR / "models" / "deepfake_efficientnet_b0.pth"
LEGACY_FACE_PATH = BASE_DIR / "model" / "deepfake_efficientnet_b0.pth"
AI_GEN_PATH = BASE_DIR / "models" / "ai_generated_image_detector.pth"


class ImageDetector:
    """Multi-modal image detector supporting both AI-generation and face-swap detection."""

    def __init__(
        self,
        face_swap_path: Path | str | None = None,
        ai_gen_path: Path | str | None = None,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Resolve paths
        self.face_swap_path = Path(face_swap_path) if face_swap_path else (
            FACE_SWAP_PATH if FACE_SWAP_PATH.exists() else LEGACY_FACE_PATH
        )
        self.ai_gen_path = Path(ai_gen_path) if ai_gen_path else AI_GEN_PATH

        self.face_swap_model: torch.nn.Module | None = None
        self.ai_gen_model: torch.nn.Module | None = None

        self.face_fake_idx: int = 1
        self.ai_gen_idx: int = 1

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

    def reload_model(self) -> None:
        """Loads both face-swap and AI-generated image models."""
        self._load_face_swap_model()
        self._load_ai_gen_model()

    def _load_face_swap_model(self) -> None:
        path = self.face_swap_path
        if not path.exists():
            if FACE_SWAP_PATH.exists():
                path = FACE_SWAP_PATH
            elif LEGACY_FACE_PATH.exists():
                path = LEGACY_FACE_PATH
            else:
                self.face_swap_model = None
                return

        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            model = efficientnet_b0(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier[1] = torch.nn.Linear(in_features, 2)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            self.face_swap_model = model

            class_to_idx = checkpoint.get("class_to_idx", {"real": 0, "fake": 1})
            self.face_fake_idx = class_to_idx.get("fake", 1)
            print(f"[ImageDetector] Face-swap model loaded from {path} (fake_idx={self.face_fake_idx})")
        except Exception as exc:
            print(f"[ImageDetector] Could not load face-swap model: {exc}")
            self.face_swap_model = None

    def _load_ai_gen_model(self) -> None:
        if not self.ai_gen_path.exists():
            self.ai_gen_model = None
            return

        try:
            checkpoint = torch.load(self.ai_gen_path, map_location=self.device, weights_only=False)
            model = efficientnet_b0(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier[1] = torch.nn.Linear(in_features, 2)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            self.ai_gen_model = model

            class_to_idx = checkpoint.get("class_to_idx", {"real": 0, "ai": 1})
            self.ai_gen_idx = class_to_idx.get("ai", 1)
            print(f"[ImageDetector] AI-gen model loaded from {self.ai_gen_path} (ai_idx={self.ai_gen_idx})")
        except Exception as exc:
            print(f"[ImageDetector] Could not load AI-gen model: {exc}")
            self.ai_gen_model = None

    @property
    def is_ready(self) -> bool:
        """System is ready if at least one genuine model is loaded."""
        return (self.face_swap_model is not None) or (self.ai_gen_model is not None)

    @property
    def face_swap_ready(self) -> bool:
        return self.face_swap_model is not None

    @property
    def ai_gen_ready(self) -> bool:
        return self.ai_gen_model is not None

