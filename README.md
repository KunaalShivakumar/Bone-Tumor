# Bone Tumor Detection

An AI-assisted Flask web app for bone tumor image classification. The app lets a user upload a scan image, preview it, and compare predictions from three trained deep-learning models:

- Basic CNN
- VGG16
- DenseNet121

The app also shows an ensemble conclusion, model confidence bars, and reliability status based on model agreement.

## Features

- Modern interactive Home page
- Drag-and-drop image upload
- Image preview before prediction
- CNN, VGG16, and DenseNet121 model outputs
- Ensemble prediction result
- Confidence bars and reliability status
- Local Flask web app

## Project Structure

```text
BONE_TUMOR/
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- .gitattributes
`-- bone_tumor_proj/
    `-- BONE TUMOR FINAL/
        |-- app.py
        |-- 1_cnn.h5
        |-- 2_vgg.h5
        |-- 3_densenet.h5
        |-- templates/
        |-- static/
        |   `-- uploads/
        `-- documents/
```

## Requirements

- Python 3.12 was used locally.
- TensorFlow is installed from `requirements.txt`.
- The trained `.h5` model files are included in the project.

If TensorFlow installation fails on another machine, use Python 3.10 or 3.11.

## Run Locally

From the repository root:

```powershell
python -m venv .v
.\.v\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
cd "bone_tumor_proj\BONE TUMOR FINAL"
python app.py
```

Open:

```text
http://127.0.0.1:5000/
```

## Prediction Notes

This project is for educational and demonstration use. It is not a medical diagnosis tool.

Prediction quality depends heavily on:

- Image similarity to training data
- Image clarity and crop
- Scan type
- Class balance in the dataset
- Model validation quality

The current app improves stability by:

- Combining three model predictions into an ensemble result
- Averaging predictions across original and horizontally flipped image inputs
- Showing confidence and model agreement reliability

A verified 95% accuracy target requires retraining/fine-tuning and validation on a labeled dataset that matches the intended real-world image source.

## GitHub Notes

The virtual environments and cache files are ignored by `.gitignore`.

The local training/validation dataset folder is also ignored:

```text
bone_tumor_proj/BONE TUMOR FINAL/bone_tumor_fused_data/
```

This keeps the GitHub repository focused on the runnable demo app. The training and evaluation scripts are included, but they require the dataset to be restored locally before retraining or re-evaluating models.

Runtime upload images are ignored too. The repository keeps `static/uploads/.gitkeep` so Flask has an upload directory after cloning.

The model files are large but each is under GitHub's 100 MB single-file limit:

- `1_cnn.h5`
- `2_vgg.h5`
- `3_densenet.h5`

If GitHub rejects large files later, use Git LFS for the `.h5` files.

## Recommended Push Flow

After adding your GitHub remote URL:

```powershell
git add .
git commit -m "Initial bone tumor detection app"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

## Main Commands

Run app:

```powershell
cd "bone_tumor_proj\BONE TUMOR FINAL"
..\..\.v\Scripts\python.exe app.py
```

Check dependencies:

```powershell
pip install -r requirements.txt
```
