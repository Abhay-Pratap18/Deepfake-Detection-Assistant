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
## 5. Train the model

After the dataset folders are populated and the class mapping is confirmed:

```powershell
python train_model.py --epochs 5 --batch-size 16 --pretrained
```

`--pretrained` starts from ImageNet weights and may download them. Omit it to initialise from random weights (usually much harder to train well). Training time depends on your computer and dataset. The best validation checkpoint is saved to:

```text
model/deepfake_efficientnet_b0.pth
```

Restart `python app.py` after training so the server loads the checkpoint.

## 6. How the prototype analyses a video

1. OpenCV samples up to 30 frames at approximately one frame per second.
2. A Haar cascade detects candidate frontal faces in the sampled frames.
3. EfficientNet-B0 classifies each detected face crop.
4. The app averages crop-level fake probabilities and shows an overall estimate with analysis counts.

This is a baseline prototype. Haar cascades can miss profiles, occluded faces, or small faces. Simple averaging can hide short manipulation segments. Robust deepfake detection requires careful dataset selection, video-level evaluation, temporal modelling, calibration, and testing across unseen generators and compression conditions.

## 7. Project folders

```text
app.py                 Flask routes and upload handling
detector.py            OpenCV frame sampling and PyTorch inference
train_model.py         Model training script
templates/index.html   Website layout
static/style.css       Website styling
static/app.js          Upload and results interactions
model/                 Trained checkpoint goes here
data/                  Dataset goes here
uploads/               Temporary uploads (removed after each request)
```

## Troubleshooting

- **`No module named cv2`**: activate `.venv`, then run `pip install -r requirements.txt`.
- **PyTorch / torchvision installation problem**: use the official PyTorch install selector for your operating system and hardware, then install the remaining requirements.
- **Model not ready**: the checkpoint is missing. Prepare the dataset, fix the class mapping, and train the model.
- **No clear face detected**: use a video with a visible, front-facing face and adequate resolution.
- **Poor predictions**: check data quality, class balance, duplicate/source-video leakage, and evaluate on an independent test dataset. Do not rely on training accuracy alone.

## Safety and limitations

- This app is an educational prototype, not a forensic certification tool.
- A high confidence score does not guarantee correctness.
- Never use the output alone to accuse someone or make a high-impact decision.
- Keep model and dataset licences, consent, and privacy requirements in mind.
