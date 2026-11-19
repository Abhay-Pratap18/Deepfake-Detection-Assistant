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
        "y_true": y_true,
        "y_pred": y_pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the Genuine Deepfake Detection Assistant EfficientNet-B0 Model."
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training/eval")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for AdamW")
    parser.add_argument(
        "--pretrained",
        action="store_true",
        default=True,
        help="Use ImageNet pretrained initialization for backbone feature extraction",
    )
    args = parser.parse_args()

    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LEGACY_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    required_dirs = [train_dir / "real", train_dir / "fake", val_dir / "real", val_dir / "fake"]
    missing = [str(p) for p in required_dirs if not p.is_dir() or not any(p.glob("*.jp*g"))]
    if missing:
        print("[ERROR] Dataset folders are empty or missing image files:")
        for m in missing:
            print(f"  - {m}")
        print("Run `python prepare_dataset.py` to populate training and validation datasets.")
        sys.exit(1)

    # Standard ImageNet preprocessing matching EfficientNet requirements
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

    train_data = RealFakeFaceDataset(train_dir, transform=train_transform)
    val_data = RealFakeFaceDataset(val_dir, transform=val_transform)

    print("=" * 70)
    print("  Deepfake Detection Assistant — EfficientNet-B0 Model Training")
    print("=" * 70)
    print(f"  Class Mapping: 0 = REAL, 1 = FAKE")
    print(f"  Training samples:   {len(train_data)} ({len([s for s in train_data.samples if s[1]==0])} real, {len([s for s in train_data.samples if s[1]==1])} fake)")
    print(f"  Validation samples: {len(val_data)} ({len([s for s in val_data.samples if s[1]==0])} real, {len([s for s in val_data.samples if s[1]==1])} fake)")
    print(f"  Epochs: {args.epochs} | Batch size: {args.batch_size} | Learning rate: {args.lr}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Compute device: {device}")

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Initialize EfficientNet-B0
    weights = EfficientNet_B0_Weights.DEFAULT if args.pretrained else None
    model = efficientnet_b0(weights=weights)

    # Replace classifier: 2 output classes [Class 0: REAL, Class 1: FAKE]
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    model.to(device)

    # Fine-tune classifier and top layers
    # Freeze bottom convolutional blocks to train efficiently and avoid overfitting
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
    best_checkpoint_path = MODELS_DIR / "deepfake_efficientnet_b0.pth"

    print("\nStarting genuine model training...")
    print("-" * 70)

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

        # Run validation
        val_metrics = evaluate(model, val_loader, device, criterion)

        cm = val_metrics["confusion_matrix"]
        tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.2f}% | "
            f"Precision: {val_metrics['precision']:.2f}% | Recall: {val_metrics['recall']:.2f}% | "
            f"F1: {val_metrics['f1']:.2f}%"
        )
        print(f"         Confusion Matrix -> [TN(Real): {tn}, FP(Real as Fake): {fp}] | [FN(Fake as Real): {fn}, TP(Fake): {tp}]")

        # Save best model based on F1-score (or accuracy)
        if val_metrics["f1"] > best_val_f1 or (val_metrics["f1"] == best_val_f1 and val_metrics["accuracy"] >= best_metrics.get("accuracy", 0)):
            best_val_f1 = val_metrics["f1"]
            best_metrics = val_metrics

            checkpoint_payload = {
                "model_state_dict": model.state_dict(),
                "class_to_idx": CLASS_TO_IDX,
                "idx_to_class": IDX_TO_CLASS,
                "architecture": "efficientnet_b0",
                "input_size": 224,
                "epoch": epoch,
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "confusion_matrix": cm.tolist(),
            }
            torch.save(checkpoint_payload, best_checkpoint_path)
            # Also keep legacy model/ directory in sync
            shutil.copy2(best_checkpoint_path, LEGACY_MODEL_DIR / "deepfake_efficientnet_b0.pth")
            print(f"  --> Saved new best checkpoint to {best_checkpoint_path.name} (Val F1: {best_val_f1:.2f}%)")

    print("\n" + "=" * 70)
    print("TRAINING & VALIDATION COMPLETE")
    print("=" * 70)
    print(f"Best Validation Accuracy:  {best_metrics.get('accuracy', 0.0):.2f}%")
    print(f"Best Validation Precision: {best_metrics.get('precision', 0.0):.2f}%")
    print(f"Best Validation Recall:    {best_metrics.get('recall', 0.0):.2f}%")
    print(f"Best Validation F1-Score:  {best_metrics.get('f1', 0.0):.2f}%")
    print(f"Best Confusion Matrix:\n{best_metrics.get('confusion_matrix')}")
    print(f"Saved Checkpoint: {best_checkpoint_path}")
    print(f"Legacy Mirror:    {LEGACY_MODEL_DIR / 'deepfake_efficientnet_b0.pth'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
