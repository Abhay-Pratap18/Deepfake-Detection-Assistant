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


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.inference_mode():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)

            preds = logits.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.cpu().tolist())

    n_samples = max(1, len(y_true))
    avg_loss = total_loss / n_samples
    acc = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0) * 100.0
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0) * 100.0
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0) * 100.0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI-Generated vs Real Image Detector.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    train_data = AIGeneratedDataset(train_dir, transform=train_transform)
    val_data = AIGeneratedDataset(val_dir, transform=val_transform)

    print("=" * 70)
    print("  AI-Generated vs Real Image Detector — Training Pipeline")
    print("=" * 70)
    print(f"  Class 0 = REAL, Class 1 = AI-GENERATED")
    print(f"  Training samples:   {len(train_data)}")
    print(f"  Validation samples: {len(val_data)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Compute device: {device}")

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    model.to(device)

    # Freeze lower blocks, train higher semantic blocks & classifier head
    for param in model.features[:6].parameters():
        param.requires_grad = False
    for param in model.features[6:].parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )

    best_val_f1 = -1.0
    best_metrics: dict[str, Any] = {}
    checkpoint_path = MODELS_DIR / "ai_generated_image_detector.pth"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_correct = 0
        train_seen = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item() * labels.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_seen += labels.size(0)

        train_loss = train_loss_total / max(1, train_seen)
        train_acc = (train_correct / max(1, train_seen)) * 100.0

        val_metrics = evaluate(model, val_loader, device, criterion)
        cm = val_metrics["confusion_matrix"]

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.2f}% | "
            f"Precision: {val_metrics['precision']:.2f}% | Recall: {val_metrics['recall']:.2f}% | "
            f"F1: {val_metrics['f1']:.2f}%"
        )
        print(f"         Confusion Matrix -> [TN(Real): {cm[0,0]}, FP: {cm[0,1]}] | [FN: {cm[1,0]}, TP(AI): {cm[1,1]}]")

        if val_metrics["f1"] > best_val_f1 or (val_metrics["f1"] == best_val_f1 and val_metrics["accuracy"] >= best_metrics.get("accuracy", 0)):
            best_val_f1 = val_metrics["f1"]
            best_metrics = val_metrics

            payload = {
                "model_state_dict": model.state_dict(),
                "class_to_idx": CLASS_TO_IDX,
                "idx_to_class": IDX_TO_CLASS,
                "architecture": "efficientnet_b0",
                "task": "ai_generated_image_detection",
                "input_size": 224,
                "epoch": epoch,
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "confusion_matrix": cm.tolist(),
            }
            torch.save(payload, checkpoint_path)
            print(f"  --> Saved new best checkpoint to {checkpoint_path.name}")

    print("\n" + "=" * 70)
    print("AI-GENERATED IMAGE MODEL TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best Validation Accuracy:  {best_metrics.get('accuracy', 0.0):.2f}%")
    print(f"Best Validation Precision: {best_metrics.get('precision', 0.0):.2f}%")
    print(f"Best Validation Recall:    {best_metrics.get('recall', 0.0):.2f}%")
    print(f"Best Validation F1-Score:  {best_metrics.get('f1', 0.0):.2f}%")
    print(f"Checkpoint saved: {checkpoint_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
