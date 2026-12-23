# Handwritten Digit Recognition (0–9)

A CNN-based handwritten digit recognition project using TensorFlow/Keras and MNIST, with a Streamlit interface for drawing or uploading a digit, prediction confidence, probability chart, and confusion matrix.

## Features
- CNN trained on the MNIST handwritten digit dataset.
- Draw a digit using an on-screen canvas.
- Upload a PNG/JPG digit image.
- Predicted digit and confidence percentage.
- Probability chart for all ten digits.
- Test-set accuracy, confusion matrix, training curves, and per-digit classification metrics.

## Requirements
- Python 3.10 or 3.11 recommended.
- Internet connection for the first MNIST dataset download.
- VS Code or another Python IDE.

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this in the current terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Train the model

```powershell
python train.py
```

Training downloads MNIST automatically the first time. It creates:
- `model/digit_cnn.keras`
- `outputs/confusion_matrix.png`
- `outputs/training_history.png`
- `outputs/metrics.json`

## Start the Streamlit app

```powershell
streamlit run app.py
```

Streamlit prints a local URL, normally `http://localhost:8501`.

## Project structure

```text
handwritten_digit_recognition/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── model/
│   └── digit_cnn.keras       # generated after training
└── outputs/
    ├── confusion_matrix.png  # generated after training
    ├── training_history.png  # generated after training
    └── metrics.json          # generated after training
```

## How it works
1. MNIST images are grayscale 28×28 pixel images with ten labels (0–9).
2. Pixel values are normalized to 0–1.
3. A CNN learns image features through convolution and pooling layers.
4. The final softmax layer returns ten class probabilities.
5. The app preprocesses a drawing/upload into a centered MNIST-style 28×28 image.

## Notes and limitations
- The model is trained on MNIST, so it works best with a single, centered digit similar to the dataset.
- Real phone photos, colored backgrounds, multiple digits, and unusual handwriting may need more advanced preprocessing or additional training data.
- The confidence value is a model probability, not a guarantee of correctness.
- The confusion matrix is generated from the held-out MNIST test set, not from your own uploaded images.
