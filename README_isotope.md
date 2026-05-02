# ☢️ Gamma-Ray Isotope Classification Using CNN-BiLSTM + CGAN Augmentation

> **1D CNN · Bidirectional LSTM · Attention · Conditional GAN · Bayesian Optimisation | 25-Class Radioisotope Identification**

A deep learning pipeline for identifying radioisotopes from gamma-ray spectra. The system combines a hybrid CNN-BiLSTM architecture with attention, CGAN-based data augmentation, and Bayesian Optimisation for hyperparameter tuning — trained on the RADAI dataset spanning 25 isotope classes.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Isotope Classes](#isotope-classes)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Pipeline & Usage](#pipeline--usage)
- [Models](#models)
- [Architecture Details](#architecture-details)
- [Results](#results)
- [Limitations](#limitations)
- [Future Scope](#future-scope)

---

## Overview

Automated gamma-ray isotope identification is critical for nuclear security, medical physics, and environmental monitoring. This project builds a complete end-to-end classification pipeline with the following components:

1. **Preprocessing** — Savitzky-Golay and Gaussian denoising, peak detection, statistical feature extraction, wavelet transformation, and StandardScaler normalisation.
2. **CGAN** — A Conditional Generative Adversarial Network trained to synthesise realistic per-class gamma-ray spectra for data augmentation.
3. **Baseline Models** — SVM (Linear kernel) and standalone 1D-CNN as classical and shallow deep learning references.
4. **BiLSTM + Attention** — A Bidirectional LSTM with self-attention for sequential spectral feature modelling.
5. **Hybrid CNN-BiLSTM** — A 1D-CNN front-end that extracts local spectral features, feeding into a BiLSTM+Attention block for long-range temporal dependencies.
6. **Bayesian Optimisation** — Gaussian Process-based hyperparameter search (learning rate, dropout, weight decay, LR scheduler gamma) applied to all deep models.
7. **Final Model** — The best configuration (CNN-BiLSTM + CGAN augmentation + BO) achieves **74.78% validation accuracy** across 25 isotope classes.

---

## Isotope Classes

The system classifies 25 radioisotope categories:

| # | Class | # | Class | # | Class |
|---|---|---|---|---|---|
| 1 | BKG (Background) | 10 | Am-241 | 19 | F-18 |
| 2 | K-40 | 11 | FGPu | 20 | Sr-90 |
| 3 | Th-232 | 12 | MGPu | 21 | Co-57 |
| 4 | Ra-226 | 13 | IC-99m | 22 | Ir-192 |
| 5 | NatU | 14 | Tl-201 | 23 | Ba-133 |
| 6 | DepletedU | 15 | Cu-67 | 24 | Cs-137 |
| 7 | RefinedU | 16 | Lu-177 | 25 | Co-60 |
| 8 | LEU | 17 | Xe-133 | | |
| 9 | HEU | 18 | I-131 | | |

---

## Project Structure

```
├── preprocessing.ipynb        # Data loading, denoising, feature extraction, train/val/test split
├── CGAN.ipynb                 # Conditional GAN training for synthetic spectra generation
├── ML_BASELINE.ipynb          # SVM baseline + evaluation with/without CGAN augmentation
├── BI_LSTM.ipynb              # BiLSTM + Attention model (no BO, no CGAN)
├── HYBRID.ipynb               # CNN-BiLSTM Hybrid model (no BO, no CGAN)
├── WITHOUT.ipynb              # Ablation: all models without CGAN augmentation
├── BI-LSTM_WITH_BO.ipynb      # BiLSTM + 1D-CNN + Hybrid — all with Bayesian Optimisation + CGAN
├── FINAL.ipynb                # Final full pipeline — best models with CGAN + BO
├── models/
│   ├── best_bilstm_model.pth      # Best BiLSTM checkpoint
│   ├── best_model.pth             # Best CNN-BiLSTM Hybrid checkpoint
│   ├── best_cnn_model.pth         # Best 1D-CNN checkpoint
│   └── cgan_generator_final.pth   # Trained CGAN generator
├── X_train_smoothed_normalized.pt # Preprocessed training features
├── y_train_encoded.pt             # Encoded training labels
├── X_full_smoothed_normalized.pt  # Full dataset features
└── y_full_encoded.pt              # Full dataset labels
```

> **Note:** Model `.pth` files and preprocessed `.pt` tensor files are not included due to size. Generate them by running the notebooks in order.

---

## Dataset

**RADAI Gamma-Ray Spectra Dataset**

| Property | Value |
|---|---|
| Format | HDF5 (`.h5`) |
| File | `spectra_train_val_test.h5` |
| Classes | 25 isotopes |
| Split | 70% train / 15% val / 15% test (stratified, seed=42) |
| Input | 1D gamma-ray channel counts per spectrum |

**Download:** [https://www.kaggle.com/datasets/lucasserafini/radai-gamma-ray-spectra](https://www.kaggle.com/datasets/lucasserafini/radai-gamma-ray-spectra)

*(DOI: 10.7941/D1XC97 — search "RADAI gamma-ray spectra" on Kaggle if the link changes)*

Place the downloaded file at:
```
doi_10_7941_D1XC97__v20230530/spectra_train_val_test.h5
```

---

## Installation

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install numpy pandas h5py scipy PyWavelets scikit-learn matplotlib seaborn
```

Full requirements:

```
torch>=2.0.0
numpy>=1.24.0
pandas>=1.5.0
h5py>=3.8.0
scipy>=1.10.0
PyWavelets>=1.4.0
scikit-learn>=1.2.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

```bash
pip install -r requirements.txt
```

GPU support (optional but recommended for training):
- NVIDIA CUDA-capable GPU
- CUDA Toolkit 11.8+

---

## Pipeline & Usage

Run the notebooks **in this order**:

### Step 1 — Preprocess the data

```
preprocessing.ipynb
```

- Loads `spectra_train_val_test.h5`
- Applies Savitzky-Golay smoothing (`window=11, polyorder=2`) and Gaussian denoising (`sigma=2`)
- Extracts statistical and peak-based features
- Performs wavelet transformation (Daubechies `db4`, level 3)
- Stratified 70/15/15 split (seed=42)
- Saves: `X_train_scaled.pt`, `X_train_smoothed.pt`, `X_full_smoothed_normalized.pt`, `y_*.pt`

### Step 2 — Train the CGAN

```
CGAN.ipynb
```

- Trains a Conditional GAN on real training spectra
- Generator: `latent_dim=128` + class embedding → 4-layer MLP with BatchNorm + LeakyReLU
- Saves: `cgan_generator_final.pth`, `cgan_generator_improved.pth`

### Step 3 — Run the ML baseline

```
ML_BASELINE.ipynb
```

- Trains an SVM (Linear kernel) on preprocessed features
- Evaluates with and without CGAN augmentation

### Step 4 — Train individual deep models (ablation — no BO, no CGAN)

```
BI_LSTM.ipynb    # BiLSTM + Attention standalone
HYBRID.ipynb     # CNN-BiLSTM Hybrid standalone
WITHOUT.ipynb    # All models without CGAN augmentation
```

### Step 5 — Train with Bayesian Optimisation + CGAN

```
BI-LSTM_WITH_BO.ipynb
```

- Runs Gaussian Process-based BO to find optimal hyperparameters for BiLSTM, 1D-CNN, and Hybrid
- Trains final models using best BO parameters + CGAN-augmented data

### Step 6 — Final evaluation

```
FINAL.ipynb
```

- Loads all best checkpoints
- Full evaluation: classification report, confusion matrix, ROC curves, PR curves, per-class accuracy bar chart, spectral fitting curves
- Generates publication-quality plots at 300 DPI

---

## Models

### 1. SVM Baseline

Classical machine learning reference using a Linear SVM on preprocessed spectral features. No deep learning, no augmentation.

### 2. 1D-CNN

A shallow convolutional network operating directly on the 1D spectral channel sequence. Used both as a standalone model and as the feature-extraction front-end in the hybrid.

### 3. BiLSTM + Attention

A Bidirectional LSTM with a self-attention layer to capture long-range spectral dependencies. Trained with `WeightedRandomSampler` to handle class imbalance.

### 4. CNN-BiLSTM Hybrid (primary model)

The 1D-CNN front-end extracts local spectral features, which are then processed by a BiLSTM+Attention block for sequential modelling.

**Architecture:**

```
Input (1D gamma-ray spectrum)
    │
    ▼
Conv1d(1 → 16, kernel=3, padding=1) + ELU
    │
    ▼
BiLSTM(input_size=16, hidden_size=32, bidirectional=True)
    │                    output: 64-dim per timestep
    ▼
Attention(Linear 64 → 1)  →  weighted context vector (64-dim)
    │
    ▼
Linear(64 → 25 classes)
```

### 5. CGAN

Generates class-conditional synthetic gamma-ray spectra to balance training data.

**Generator architecture:**

```
Noise (128-dim) + Class Embedding (128-dim)  →  concat (256-dim)
    │
Linear(256) → BatchNorm → LeakyReLU(0.2)
    │
Linear(512) → BatchNorm → LeakyReLU(0.2)
    │
Linear(1024) → BatchNorm → LeakyReLU(0.2)
    │
Linear(512) → BatchNorm → LeakyReLU(0.2)
    │
Linear(spectrum_length) → Tanh
```

---

## Architecture Details

### Bayesian Optimisation

Hyperparameter search uses a Gaussian Process surrogate model (`sklearn.gaussian_process.GaussianProcessRegressor` with ConstantKernel × RBF) and Expected Improvement (EI) acquisition function. Each BO trial runs 10 epochs to estimate the proxy validation accuracy before committing to a full 200-epoch run.

**Search space:**

| Hyperparameter | Description |
|---|---|
| `lr` | Learning rate (continuous, log-scale) |
| `dropout` | Dropout probability (continuous [0, 1]) |
| `weight_decay` | AdamW weight decay (continuous, log-scale) |
| `gamma` | StepLR scheduler decay factor (continuous) |

**Best parameters found (BiLSTM):**

| Hyperparameter | Value |
|---|---|
| Learning rate | 0.001569 |
| Dropout | 0.1624 |
| Weight decay | 0.000582 |
| Gamma | 2.732 |

### Training Configuration

| Setting | Value |
|---|---|
| Max epochs | 200 |
| Batch size | 512 (GPU) |
| Optimiser | AdamW |
| LR schedule | StepLR with warm-up |
| Early stop patience | 20–50 epochs (val accuracy) |
| CGAN synthetic samples | 20,000 per class |
| Random seed | 42 |
| Loss function | CrossEntropyLoss |
| Sampler | WeightedRandomSampler (class-balanced) |

---

## Results

### Model Comparison

| Model | CGAN Augmentation | Bayesian BO | Validation Accuracy |
|---|---|---|---|
| SVM (Linear) | ✗ | ✗ | ~31% |
| 1D-CNN | ✗ | ✗ | ~44% |
| 1D-CNN | ✗ | ✗ (ablation) | ~57.8% |
| BiLSTM + Attention | ✗ | ✗ | ~75% (macro F1 ~0.79) |
| CNN-BiLSTM Hybrid | ✗ | ✗ | ~67% |
| CNN-BiLSTM Hybrid | ✓ | ✓ | **74.78%** |

### Best Model — CNN-BiLSTM + CGAN + BO (selected class F1 scores)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| BKG | 0.75 | 0.53 | 0.62 |
| K-40 | 0.72 | 0.74 | 0.73 |
| Th-232 | 0.66 | 0.76 | 0.70 |
| Ra-226 | 0.64 | 0.77 | 0.70 |
| NatU | 0.78 | 0.64 | 0.70 |
| Am-241 | 0.72 | 0.81 | 0.76 |
| IC-99m | 0.81 | 0.86 | 0.83 |
| Tl-201 | 0.83 | 0.88 | 0.85 |
| Xe-133 | 0.86 | 0.87 | 0.86 |
| F-18 | 0.80 | 0.89 | 0.85 |
| **Overall** | | | **74.78%** |

### Most Confused Class Pairs

The hardest boundaries are physically expected due to spectral overlap:

| Confusion | Reason |
|---|---|
| RefinedU ↔ DepletedU | Similar uranium enrichment spectral signatures |
| FGPu ↔ MGPu | Plutonium grade spectral similarity |
| NatU ↔ BKG | Low-activity natural uranium close to background |
| BKG ↔ DepletedU | Low count-rate overlap |

### Effect of CGAN Augmentation (ablation)

| Model | Without CGAN | With CGAN | Gain |
|---|---|---|---|
| BiLSTM | ~57.8% | ~75%+ | +17%+ |
| 1D-CNN | ~44% | ~58% | +14% |
| CNN-BiLSTM Hybrid | ~57.8% | **74.78%** | +17% |

CGAN augmentation consistently improves all models, with the largest absolute gain on the hybrid architecture.

---

## Limitations

1. **Background class (BKG)** — Consistently the hardest class due to spectral overlap with low-activity sources; F1 scores remain below 0.65 across all configurations.
2. **Simulated data** — The RADAI dataset uses calibrated/simulated spectra; real-world performance may differ due to detector geometry, shielding, and environmental noise not present in training.
3. **2D information not used** — Each spectrum is treated as an independent 1D measurement; no multi-measurement temporal sequences are modelled.
4. **BO iteration count** — Gaussian Process BO was run for a limited number of iterations due to compute constraints; extended search may yield further gains.
5. **CGAN quality not formally measured** — Synthetic spectra realism has not been benchmarked against physics-based simulation tools.

---

## Future Scope

1. **Transformer architectures** — Replace or augment the BiLSTM with a 1D Transformer encoder for better long-range spectral dependency modelling.
2. **Multi-detector generalisation** — Incorporate spectra from multiple detector types (NaI, HPGe, CdZnTe) for detector-agnostic models.
3. **Physical context features** — Add dose-rate, distance, and shielding information as auxiliary inputs to improve discrimination of low-activity classes.
4. **Real-world field validation** — Evaluate on spectra collected from portable radiation detection devices in operational settings.
5. **Diffusion-based augmentation** — Replace CGAN with a conditional diffusion model for higher-fidelity synthetic spectra generation.
6. **Quantitative CGAN evaluation** — Adapt Fréchet Inception Distance (FID) for 1D signals to formally measure generator quality.
7. **Online/incremental learning** — Adapt the model to new isotope signatures without full retraining.

---

## ⚠️ Disclaimer

This system is a **research tool** for radioisotope classification from gamma-ray spectra. It is not certified for use in safety-critical nuclear security, safeguards, or medical dosimetry applications without further validation and regulatory approval.
