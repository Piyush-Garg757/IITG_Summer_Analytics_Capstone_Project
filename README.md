# 🌍 NDVI Land Cover Classification

## IIT Guwahati Summer Analytics 2025 — Capstone Project

> **Multiclass Logistic Regression** for satellite‑derived NDVI time‑series land cover classification across 6 classes: *Water, Impervious, Farm, Forest, Grass, Orchard*.

---

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Denoising Strategy](#denoising-strategy)
- [Feature Engineering](#feature-engineering)
- [Model & Tuning](#model--tuning)
- [Setup & Usage](#setup--usage)
- [Results](#results)

---

## Problem Statement

Classify land cover types using **27 NDVI (Normalised Difference Vegetation Index)** measurements captured over a ~18‑month window (Jan 2014 – Jul 2015). The dataset contains:

| Challenge            | Description                                         |
|----------------------|-----------------------------------------------------|
| **Missing Data**     | Cloud cover & bad polygons cause sparse NaN values  |
| **Sensor Noise**     | Atmospheric interference creates NDVI spikes/dips   |
| **Class Imbalance**  | Forest ≈ 6 159 samples vs. Orchard ≈ 30 samples     |
| **Model Constraint** | Only **Logistic Regression** may be used            |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    app.py (entry point)                 │
│  • CLI args (--n_iter, --no-cache)                      │
│  • 5-step orchestration pipeline                        │
└────────────────────────┬────────────────────────────────┘
                         │
         ┌───────────────▼───────────────┐
         │      src/data_stream.py       │
         │  • path resolution            │
         │  • raw data validation        │
         │  • MD5 cache (processed/)     │
         │  • data quality summaries     │
         │  • submission I/O             │
         └───────────────┬───────────────┘
                         │
         ┌───────────────▼───────────────┐
         │     src/ml_pipeline.py        │
         │  • data preparation           │
         │  • hyperparameter search      │
         │  • model evaluation           │
         │  • artefact persistence       │
         └───────────────┬───────────────┘
                         │
         ┌───────────────▼───────────────┐
         │       src/utils.py            │
         │  • temporal imputation        │
         │  • Savitzky–Golay denoising   │
         │  • feature engineering        │
         │    (43 derived features)      │
         └───────────────────────────────┘
```

**Data Flow:**

```
Raw CSV → Validation → Imputation → Denoising → Feature Engineering → Scaling → Logistic Regression
                ↓                                        ↓
           (data_stream)                          (cached to disk)
```

---

## Project Structure

```
Project/
├── app.py                    # single entry point (CLI)
├── requirements.txt          # python dependencies
├── README.md                 # ← you are here
├── hacktrain.csv             # training data (8 001 rows)
├── hacktest.csv              # test data (2 846 rows)
├── submission.csv            # generated predictions
│
├── src/
│   ├── __init__.py           # public API exports
│   ├── utils.py              # imputation, denoising, features
│   ├── ml_pipeline.py        # model training & inference
│   └── data_stream.py        # validation, caching, I/O
│
├── models/
│   ├── logistic_model.pkl    # trained model
│   ├── scaler.pkl            # fitted StandardScaler
│   └── label_encoder.pkl     # fitted LabelEncoder
│
├── data/
│   ├── raw/                  # original data backups
│   └── processed/            # cached preprocessed data
│
└── notebooks/
    ├── 01_eda.ipynb           # exploratory data analysis
    └── 02_model_training.ipynb# interactive model training
```

---

## Denoising Strategy

### 1. Temporal Interpolation (Missing Value Imputation)

NDVI time‑series gaps are caused by cloud cover and faulty polygons. We use a **layered imputation** strategy:

| Layer | Method                                           | Rationale                                        |
|-------|--------------------------------------------------|--------------------------------------------------|
| 1     | **Linear interpolation** (row‑wise, across time) | Preserves temporal trends; ideal for seasonal signals |
| 2     | **Forward‑fill + Back‑fill**                     | Catches edge NaN values that interpolation cannot reach |
| 3     | **Column‑median fallback**                       | Handles the rare fully‑missing row by using population median |
| 4     | **Zero fallback**                                | Final safety net if entire column is NaN           |

### 2. Savitzky–Golay Smoothing

After imputation, we apply a **Savitzky–Golay filter** (window = 7, polynomial order = 2) to smooth high‑frequency noise:

| Property                       | Savitzky–Golay Advantage                                       |
|--------------------------------|----------------------------------------------------------------|
| **Edge preservation**          | Retains seasonal peaks & troughs (unlike moving average)       |
| **No phase shift**             | Output is aligned with input timestamps                        |
| **Adaptive window**            | Automatically adjusts if time points < default window          |
| **Proven in remote sensing**   | Standard denoising method in MODIS / Landsat NDVI literature   |

---

## Feature Engineering

Since only Logistic Regression is permitted, we compensate with **43 engineered features** across 8 categories:

| Category                | Features                                           | Purpose                                     |
|-------------------------|----------------------------------------------------|---------------------------------------------|
| **Basic Statistics**    | mean, std, min, max, range, median                 | Overall NDVI level                          |
| **Seasonal Aggregates** | per‑season mean, max, std, variance (×4 seasons)   | Phenological profiles                       |
| **Phenology**           | peak index, trough index, green‑up rate, senescence rate | Growth cycle timing                         |
| **Spectral**            | Area Under Curve (trapezoidal)                     | Total vegetation vigour                     |
| **Variability**         | CV, skewness, kurtosis                             | Distribution shape                          |
| **Rate of Change**      | mean abs diff, max diff, seasonal deltas (×3)      | Temporal dynamics                          |
| **Percentiles**         | p10, p25, p75, p90, IQR                            | Robust distributional features             |
| **Ratios**              | max/mean ratio, range/median ratio                 | Normalised shape descriptors               |

---

## Model & Tuning

### Logistic Regression Configuration

```python
LogisticRegression(
    multi_class="multinomial",
    class_weight="balanced",     # handles 200:1 imbalance
    solver="saga",               # supports L1 & L2, scales well
    max_iter=5000,
)
```

### Hyperparameter Search

**RandomizedSearchCV** with 80 iterations, 5‑fold stratified CV:

| Parameter          | Search Space             |
|--------------------|--------------------------|
| `penalty`          | L1, L2                   |
| `C`                | Uniform(0.001, 1000)     |
| `solver`           | saga                     |
| Scoring            | F1 Macro                 |

### Class Imbalance Handling

- `class_weight='balanced'` automatically up‑weights minority classes (Orchard, Grass, Water).
- Stratified K‑Fold ensures all folds contain representative class distributions.

---

## Setup & Usage

### Prerequisites

- Python 3.9+

### Installation

```bash
pip install -r requirements.txt
```

### Run the Pipeline

```bash
# default run (80 search iterations, caching enabled)
python app.py

# custom iterations
python app.py --n_iter 120

# force reprocessing (skip cache)
python app.py --no-cache
```

This will:
1. **Validate** raw CSVs (schema, column counts, NaN audit)
2. **Preprocess** — impute → denoise → engineer 43 features (cached for reruns)
3. **Tune** — RandomizedSearchCV over L1/L2, C values (80 × 5‑fold)
4. **Evaluate** — print classification report with per‑class metrics
5. **Save** — `submission.csv` (format: `ID,class`) and model artefacts to `models/`

### Output Format

```csv
ID,class
1,forest
2,water
3,impervious
...
```

---

## Results

> Results are populated after running `python app.py`.

| Metric           | Score |
|------------------|-------|
| Accuracy         | —     |
| F1 Macro (CV)    | —     |
| F1 Macro (Train) | —     |

---

## Technical Notes

- **All variable names** follow strict lowercase convention (`df`, `x`, `y`, `mdl`, `scl`, `le`).
- **Type hints** use `int` exclusively; no `long long` types are used anywhere.
- **No models other than Logistic Regression** are used in the pipeline.
- **Preprocessed data** is cached with MD5 hash invalidation — modifying the CSV triggers automatic recomputation.
- **Notebooks** in `notebooks/` provide interactive EDA and step‑by‑step model training for exploration.

---

## License

This project is submitted as part of the **IIT Guwahati Summer Analytics 2025 Hackathon**.

---

*Built with scikit‑learn, scipy, pandas, and numpy.*
