# Brain Tumor MRI Classification Pipeline

An end-to-end pipeline for classifying brain MRI scans into four classes: **glioma**, **meningioma**, **pituitary tumor**, and **no tumor**.

## Pipeline

1. **Imports & Set-up**
2. **Dataset Audit** — corrupt image checks, class/label checks, duplicate detection, train/test leakage check via hashing
3. **Exploratory Data Analysis** — class distribution, image size distribution, RGB/grayscale consistency, sample visualizations
4. **Validation Split** — stratified split carved out of training data only; test set kept frozen
5. **OpenCV Image Analysis** — exploratory grayscale/blur/thresholding/contour detection (not used as model input)
6. **Preprocessing & Augmentation** — EXIF-based orientation fix, RGB conversion, resize, normalization; augmentation applied to training data only
7. **Model Benchmarking** — Custom CNN, ResNet18, EfficientNet-B0, MobileNetV3, compared on validation accuracy/F1/tumor recall/false-negative rate
8. **Model Selection**
9. **Final Test Evaluation**
10. **Explainability** — Grad-CAM visualizations
11. **Error Analysis**
12. **Artifact Saving**

## Dataset

4 classes, balanced across splits:

| Split    | glioma | meningioma | notumor | pituitary |
|----------|-------:|-----------:|--------:|----------:|
| Training |  1,400 |      1,400 |   1,400 |     1,400 |
| Testing  |    400 |        400 |     400 |       400 |

## Results

Validation benchmark across candidate models:

| Model          | Accuracy | F1     | Tumor Recall | FN Rate | Training Time (s) |
|----------------|---------:|-------:|--------------:|--------:|-------------------:|
| ResNet18       | 0.9830   | 0.9830 | 0.9964        | 0.0036  | 307 |
| EfficientNet-B0| 0.9804   | 0.9804 | 0.9976        | 0.0024  | 452 |
| MobileNetV3    | 0.9446   | 0.9433 | 0.9786        | 0.0214  | 137 |
| Custom CNN     | 0.8786   | 0.8780 | 0.9905        | 0.0095  | 173 |

**Best model: EfficientNet-B0**, evaluated on the held-out test set:

- Accuracy: **94.7%**
- Precision: **95.1%**
- Recall: **94.7%**
- F1: **94.6%**
- Tumor recall: **96.8%**
- False negative rate: **3.2%**
- ROC AUC (macro, OvR): **0.994**

## Project Structure

```
├── brain_tumor_modeling.ipynb   # Full pipeline notebook
├── data/
│   ├── Training/                # 4 class folders
│   └── Testing/                 # 4 class folders
├── artifacts/
│   ├── best_model_checkpoint.pt
│   ├── final_metrics.json
│   ├── model_benchmark_validation.csv
│   ├── training_histories.csv
│   ├── train_metadata.csv / val_metadata.csv / test_metadata.csv
│   ├── test_predictions.csv
│   └── confusion_matrix.png
├── main.py
└── pyproject.toml
```

## Setup

This project uses [uv](https://github.com/astral-sh/uv) for dependency management (Python >= 3.13).

```bash
uv sync
uv run jupyter notebook brain_tumor_modeling.ipynb
```

## Disclaimer

This project is for educational/research purposes and is not intended for clinical or diagnostic use.
