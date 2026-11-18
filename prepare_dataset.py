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


def download_single_image(url: str, dest_path: Path) -> bool:
    if dest_path.exists() and dest_path.stat().st_size > 1000:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DeepfakeAssistant/2.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            content = resp.read()
            if len(content) > 1000 and content[:2] == b"\xff\xd8":  # Valid JPEG
                dest_path.write_bytes(content)
                return True
    except Exception as exc:
        print(f"[Warning] Failed {url}: {exc}")
    return False


def populate_dataset(train_count: int = 250, val_count: int = 60, max_workers: int = 16):
    ensure_dirs()
    print("=" * 65)
    print("Downloading Genuine Real & Fake Faces Dataset (Sowaiba01/Deepfake)")
    print(f"Target: {train_count} real + {train_count} fake (train)")
    print(f"        {val_count} real + {val_count} fake (val)")
    print("=" * 65)

    tasks = []
    # Training real: indices 0 .. train_count - 1
    for i in range(train_count):
        filename = f"real_{i:05d}.jpg"
        url = f"{HF_BASE_URL}/real/{filename}"
        dest = TRAIN_REAL / filename
        tasks.append((url, dest))

    # Training fake: indices 0 .. train_count - 1
    for i in range(train_count):
        filename = f"fake_{i:05d}.jpg"
        url = f"{HF_BASE_URL}/fake/{filename}"
        dest = TRAIN_FAKE / filename
        tasks.append((url, dest))

    # Validation real: indices train_count .. train_count + val_count - 1
    for i in range(train_count, train_count + val_count):
        filename = f"real_{i:05d}.jpg"
        url = f"{HF_BASE_URL}/real/{filename}"
        dest = VAL_REAL / filename
        tasks.append((url, dest))

    # Validation fake: indices train_count .. train_count + val_count - 1
    for i in range(train_count, train_count + val_count):
        filename = f"fake_{i:05d}.jpg"
        url = f"{HF_BASE_URL}/fake/{filename}"
        dest = VAL_FAKE / filename
        tasks.append((url, dest))

    success = 0
    total = len(tasks)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(download_single_image, url, dest): dest for url, dest in tasks}
        for idx, fut in enumerate(as_completed(futures), 1):
            if fut.result():
                success += 1
            if idx % 50 == 0 or idx == total:
                print(f"Downloaded {idx}/{total} images ({success} successful)...")

    print(f"\n[Completed] Total successfully downloaded: {success}/{total}")
    print(f"  Train Real: {len(list(TRAIN_REAL.glob('*.jpg')))} images")
    print(f"  Train Fake: {len(list(TRAIN_FAKE.glob('*.jpg')))} images")
    print(f"  Val Real:   {len(list(VAL_REAL.glob('*.jpg')))} images")
    print(f"  Val Fake:   {len(list(VAL_FAKE.glob('*.jpg')))} images")


if __name__ == "__main__":
    t_cnt = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    v_cnt = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    populate_dataset(train_count=t_cnt, val_count=v_cnt)
