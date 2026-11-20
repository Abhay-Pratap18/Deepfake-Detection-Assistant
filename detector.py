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

    def reload_model(self) -> None:
        """Loads weights if checkpoint exists."""
        if not self.model_path.exists():
            if FACE_SWAP_CHECKPOINT.exists():
                self.model_path = FACE_SWAP_CHECKPOINT
            elif LEGACY_CHECKPOINT.exists():
                self.model_path = LEGACY_CHECKPOINT
            else:
                self.model = None
                return

        try:
            checkpoint: dict[str, Any] = torch.load(
                self.model_path, map_location=self.device, weights_only=False
            )
            model = efficientnet_b0(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier[1] = torch.nn.Linear(in_features, 2)

            state_dict = checkpoint.get("model_state_dict", checkpoint)
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            self.model = model

            # Strictly enforce Class 0 = REAL, Class 1 = FAKE
            self.class_to_idx = checkpoint.get("class_to_idx", {"real": 0, "fake": 1})
            self.fake_idx = self.class_to_idx.get("fake", 1)

            print(f"[DeepfakeDetector] Loaded weights from {self.model_path} on {self.device} (fake_idx={self.fake_idx})")
        except Exception as exc:
            print(f"[DeepfakeDetector] Could not load checkpoint from {self.model_path}: {exc}")
            self.model = None

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def _find_face_crops(self, frame: np.ndarray) -> list[np.ndarray]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        crops: list[np.ndarray] = []
        height, width = frame.shape[:2]
        for x, y, w, h in faces:
            mx, my = int(w * 0.12), int(h * 0.12)
            x1, y1 = max(0, x - mx), max(0, y - my)
            x2, y2 = min(width, x + w + mx), min(height, y + h + my)
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                crops.append(crop)
        return crops

    @torch.inference_mode()
    def _predict_crops(self, crops: list[np.ndarray]) -> list[float]:
        assert self.model is not None
        tensors = []
        for crop in crops:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            tensors.append(self.preprocess(image))
        batch = torch.stack(tensors).to(self.device)
        logits = self.model(batch)
        probs = torch.softmax(logits, dim=1)
        fake_probs = probs[:, self.fake_idx]
        return fake_probs.detach().cpu().tolist()

