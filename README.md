# Deepfake Detection Assistant

A student-project starter web app for analysing videos for possible face manipulation. The interface is built with HTML/CSS/JavaScript, the server uses Flask, video frames are sampled with OpenCV, and an EfficientNet-B0 classifier is used for face-crop predictions.

> **Important:** This repository does not include trained deepfake model weights or a dataset. Until you train the model, the app deliberately reports that AI analysis is unavailable rather than inventing a Real/Fake result. A prediction is an estimate, not proof that a video is authentic or manipulated.

## 1. Requirements

- Python 3.10 or newer (64-bit recommended)
- Windows, macOS, or Linux
- Internet access for installing Python packages; optional internet access to download ImageNet starting weights during training
- A labelled image dataset containing face crops from real and manipulated videos

## 2. Create a virtual environment (Windows PowerShell)

Open this folder in VS Code, then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

## 3. Run the website

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in your browser. The website and upload validation work before model training; actual predictions remain disabled until a trained checkpoint exists.

## 4. Prepare a labelled dataset

Place **face-crop images** into these folders:

```text
data/
  train/
    real/   # images from genuine videos
    fake/   # images from manipulated/deepfake videos
  val/
    real/
    fake/
```

Use JPG or PNG images. The folder names and labels must be correct. Keep frames from the same source video in only one split (train OR validation), not both, to reduce data leakage. Use a balanced, legally obtained dataset and follow its licence and privacy conditions. Do not use private videos or faces without appropriate permission.

The training script checks the class order produced by `ImageFolder`: `fake = 0` and `real = 1`. The inference code uses class index `0` as the fake probability. Do not rename these folders unless you also update the mapping in both `train_model.py` and `detector.py`. Keep frames from the same original video in only one split (train OR validation), not both, to reduce data leakage.
