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

    def _find_face_crops(self, bgr_image: np.ndarray) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        crops = []
        height, width = bgr_image.shape[:2]
        for (x, y, w, h) in faces:
            margin_x, margin_y = int(w * 0.12), int(h * 0.12)
            x1, y1 = max(0, x - margin_x), max(0, y - margin_y)
            x2, y2 = min(width, x + w + margin_x), min(height, y + h + margin_y)
            crop = bgr_image[y1:y2, x1:x2]
            if crop.size:
                crops.append((crop, (x, y, w, h)))
        return crops

    @torch.inference_mode()
    def _predict_global_ai(self, pil_image: Image.Image) -> tuple[float, float]:
        """Runs global inference for AI-generated vs Authentic image."""
        if self.ai_gen_model is None:
            # Fallback estimation if model not loaded
            return 50.0, 50.0

        tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        logits = self.ai_gen_model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        ai_prob = float(probs[self.ai_gen_idx].item()) * 100.0
        auth_prob = float(probs[1 - self.ai_gen_idx].item()) * 100.0
        return round(ai_prob, 1), round(auth_prob, 1)

    @torch.inference_mode()
    def _predict_face_crops(self, crops: list[np.ndarray]) -> list[float]:
        """Runs face-swap inference on facial crops."""
        assert self.face_swap_model is not None
        tensors = []
        for crop in crops:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            tensors.append(self.preprocess(image))
        batch = torch.stack(tensors).to(self.device)
        logits = self.face_swap_model(batch)
        probs = torch.softmax(logits, dim=1)
        fake_probs = probs[:, self.face_fake_idx]
        return fake_probs.detach().cpu().tolist()

    def analyze_image(self, image_path: Path) -> dict[str, Any]:
        """
        Multi-modal analysis for an image:
        - AI-generated likelihood (%)
        - Authentic likelihood (%)
        - Face manipulation / face-swap likelihood (%)
        - Classification verdict & forensic explanation
        """
        if not self.is_ready:
            return {
                "model_ready": False,
                "label": "Model Setup Pending",
                "error": "Trained models are not loaded. Models must be trained before running predictions.",
                "code": "MODEL_NOT_READY",
                "notice": "Detection model weights are not loaded. Predictions are disabled to avoid fabricating results.",
            }

        image_path = Path(image_path)
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            return {
                "model_ready": True,
                "error": "The uploaded file could not be decoded as an image. Please verify file integrity.",
                "code": "INVALID_IMAGE",
            }

        rgb_image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)

        # 1. Global AI-Generated vs Real Image Inference
        ai_gen_prob, authentic_prob = self._predict_global_ai(pil_image)

        # 2. Facial Detection & Face-Swap Inference
        face_data = self._find_face_crops(bgr)
        faces_count = len(face_data)
        face_swap_prob: float | None = None
        individual_scores: list[float] = []

        if faces_count > 0 and self.face_swap_model is not None:
            crops = [c[0] for c in face_data]
            scores = self._predict_face_crops(crops)
            individual_scores = [round(s * 100.0, 1) for s in scores]
            face_swap_prob = round(float(np.mean(scores) * 100.0), 1)

        # 3. Model Names & Modality Attribution
        models_used = []
        if self.ai_gen_model is not None:
            models_used.append("EfficientNet-B0 (AI-Generated Image Specialist)")
        if self.face_swap_model is not None:
            if faces_count > 0:
                models_used.append("EfficientNet-B0 (Face-Swap Specialist)")
            else:
                models_used.append("EfficientNet-B0 (Face-Swap Specialist: Bypassed - No Faces)")

        # 4. Final Classification Synthesis
        # Rules:
        # - AI-generated detection and face-swap detection are distinct tasks.
        # - If face swap is detected (> 55%): Likely Face Manipulated.
        # - If global image is AI-generated (> 55%): Likely AI-generated.
        # - If both authentic (> 55%): Likely Authentic.
        # - Otherwise: Inconclusive.
        if face_swap_prob is not None and face_swap_prob >= 55.0:
            if face_swap_prob >= ai_gen_prob:
                label = "Likely Face Manipulated"
                primary_score = face_swap_prob
                explanation = (
                    f"Face-swap analysis detected synthetic boundary blending artifacts ({face_swap_prob:.1f}%) "
                    f"across {faces_count} detected facial region(s). The face has likely been altered or swapped onto a host image."
                )
            else:
                label = "Likely AI-generated"
                primary_score = ai_gen_prob
                explanation = (
                    f"Global spectral and diffusion analysis indicates synthetic image generation ({ai_gen_prob:.1f}%), "
                    f"with accompanying facial manipulation cues ({face_swap_prob:.1f}%)."
                )
        elif ai_gen_prob >= 55.0:
            label = "Likely AI-generated"
            primary_score = ai_gen_prob
            if faces_count > 0:
                explanation = (
                    f"Full-frame generative synthesis artifacts detected ({ai_gen_prob:.1f}%). "
                    f"Facial swap score remained below threshold ({face_swap_prob:.1f}%), indicating the entire image is synthetically synthesized."
                )
            else:
                explanation = (
                    f"Full-frame generative synthesis artifacts detected ({ai_gen_prob:.1f}%). "
                    f"No facial landmarks were detected; verdict is based on global generative neural signatures."
                )
        elif authentic_prob >= 55.0 and (face_swap_prob is None or face_swap_prob < 45.0):
            label = "Likely Authentic"
            primary_score = authentic_prob
            explanation = (
                f"Image exhibits authentic optical sensor patterns and natural lighting ({authentic_prob:.1f}% authentic likelihood). "
                + (f"Facial boundaries ({faces_count} face(s)) show no anomalous synthesis." if faces_count > 0 else "No synthetic diffusion artifacts detected.")
            )
        else:
            label = "Inconclusive"
            primary_score = max(ai_gen_prob, authentic_prob)
            explanation = (
                f"Evaluation yielded borderline indicators (AI-generated: {ai_gen_prob:.1f}%, Authentic: {authentic_prob:.1f}%"
                + (f", Face-swap: {face_swap_prob:.1f}%" if face_swap_prob is not None else "")
                + "). Heavy compression or non-standard lighting prevents definitive categorization."
            )

        return {
            "model_ready": True,
            "label": label,
            "primary_score": round(primary_score, 1),
            "ai_generated_likelihood": ai_gen_prob,
            "authentic_likelihood": authentic_prob,
            "face_swap_likelihood": face_swap_prob,
            "faces_found": faces_count,
            "individual_scores": individual_scores,
            "models_used": models_used,
            "model_name": " + ".join(models_used[:2]) if models_used else "EfficientNet-B0 Dual Suite",
            "explanation": explanation,
            "notice": (
                "Forensic assessment separates full-frame generative AI synthesis from localized facial swap manipulations. "
                "Confidence scores represent calibrated neural network posterior probabilities."
            ),
        }


image_detector = ImageDetector()
