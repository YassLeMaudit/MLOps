<div align="center">

# MLOps — Skin Disease Classification Pipeline

**A production-grade MLOps data pipeline for multi-class skin lesion classification**

[![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org)
[![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)](https://mlflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)

*Albert School — Year 2 · ML Ops Final Project*

</div>

---

## Overview

This project implements the **data preparation stage** of a full MLOps pipeline for classifying skin lesion images across 6 clinical categories. It covers raw data ingestion, image validation, stratified splitting, class-balanced oversampling, and manifest generation — all designed to feed directly into a PyTorch training loop.

### Disease classes

| ID | Class | Label |
|----|-------|-------|
| 1 | Eczema | `eczema` |
| 2 | Melanoma | `melanoma` |
| 3 | Atopic Dermatitis | `ad` |
| 4 | Basal Cell Carcinoma | `bcc` |
| 6 | Benign Keratosis-like Lesions | `bkl` |
| 7 | Psoriasis / Lichen Planus | `pso` |

---

## Pipeline

```
data/raw/
  └─ [class folders]
        ↓
  make_dataset.py
        ├─ Image validation (corrupt files skipped)
        ├─ Stratified train/val/test split (70 / 20 / 10)
        ├─ Albumentations augmentation on oversampled minority classes
        └─ Class weights (inverse-frequency, for CrossEntropyLoss)
        ↓
data/processed/
  ├─ train/{class}/
  ├─ val/{class}/
  └─ test/{class}/
        ↓
data/interim/
  ├─ manifest_raw.csv          ← raw (filepath, label) pairs
  ├─ dataset_processed.csv     ← post-processing manifest
  ├─ class_counts.json         ← per-split class distribution
  └─ class_weights_train.json  ← normalized inverse-freq weights
        ↓
  subset_dataset.py  (optional — for fast experimentation)
        ↓
  data/interim/dataset_subset.csv
```

### Key design choices

- **Stratified split before oversampling** — val and test sets are never touched by augmentation, preventing data leakage
- **Albumentations augmentation** — horizontal flip, rotation ±15°, brightness/contrast jitter, Gaussian noise
- **Oversampling to majority class count** — all train classes are balanced to `max` class size
- **Class weights** — auto-computed and ready to pass to `torch.nn.CrossEntropyLoss(weight=...)`

---

## Tech stack

| Layer | Tech |
|-------|------|
| Language | Python 3.11 |
| Deep learning | PyTorch 2.9, torchvision |
| Image processing | Pillow, OpenCV, Albumentations |
| Experiment tracking | MLflow |
| Model serving | FastAPI + Uvicorn |
| Object storage | MinIO (S3-compatible) |
| Data management | pandas, scikit-learn |
| Package manager | uv |
| Code quality | black, flake8, isort, pre-commit |
| Testing | pytest + pytest-cov |

---

## Getting started

### Prerequisites

- Python 3.11
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

### Installation

```bash
# Clone
git clone https://github.com/YassLeMaudit/MLOps.git
cd MLOps

# Install dependencies with uv
uv sync

# Or with pip
pip install -e .
```

### Data setup

Place the raw dataset folders inside `data/raw/` following this structure:

```
data/raw/
├── 1. Eczema 1677/
├── 2. Melanoma 15.75k/
├── 3. Atopic Dermatitis - 1.25k/
├── 4. Basal Cell Carcinoma (BCC) 3323/
├── 6. Benign Keratosis-like Lesions (BKL) 2624/
└── 7. Psoriasis pictures Lichen Planus and related diseases - 2k/
```

### Run the pipeline

```bash
# Basic preprocessing (no balancing)
python -m src.data.make_dataset

# With class balancing (oversampling minority classes to majority count)
python -m src.data.make_dataset --balance

# Create a smaller subset for fast experimentation
python -m src.data.subset_dataset \
  --train-size 1500 \
  --split-train 0.7 \
  --split-val 0.2 \
  --split-test 0.1
```

---

## Project structure

```
MLOps/
├── src/
│   ├── data/
│   │   ├── make_dataset.py      # Full preprocessing pipeline
│   │   └── subset_dataset.py    # Stratified subset sampler
│   └── utils/
│       └── config.py            # Paths, classes, split ratios, augmentation config
├── data/
│   ├── raw/                     # Source images (gitignored)
│   ├── processed/               # Resized + split images (gitignored)
│   └── interim/                 # CSVs, class counts, weights (gitignored)
├── main.py
├── pyproject.toml
└── uv.lock
```

---

## Configuration

All pipeline parameters are centralized in [`src/utils/config.py`](src/utils/config.py):

```python
IMG_SIZE  = (224, 224)
SPLIT     = {"train": 0.7, "val": 0.2, "test": 0.1}
SEED      = 42
BALANCING = {
    "strategy": "oversample",
    "target":   "max",      # upsample to largest class
    "augment":  True,       # apply Albumentations on duplicates
}
```

---

## License

Academic project — Albert School 2025–2026.
