# Adversarially Robust Intrusion Detection System -- Complete Project Deep Dive

---

## Table of Contents

1. [Project Overview](#1--project-overview)
2. [System Architecture](#2--system-architecture)
3. [Folder & File Structure](#3--folder--file-structure)
4. [Tech Stack Explanation](#4--tech-stack-explanation)
5. [Code Deep Dive](#5--code-deep-dive)
6. [Execution Flow](#6--execution-flow)
7. [Key Concepts & Theory](#7--key-concepts--theory)
8. [Error Handling & Edge Cases](#8--error-handling--edge-cases)
9. [How to Run the Project](#9--how-to-run-the-project)
10. [Improvements & Scalability](#10--improvements--scalability)
11. [Interview Questions](#11--interview-questions)
12. [Summary Cheat Sheet](#12--summary-cheat-sheet)

---

## 1. Project Overview

### What the Project Does (Simple Terms)

This project is a **Network Intrusion Detection System (IDS)** that monitors network traffic and identifies cyberattacks. What makes it special is its **three-tier architecture** and its ability to defend itself against **adversarial attacks** -- crafted inputs specifically designed to fool AI models.

Think of it like a building security system with three checkpoints:
- **Checkpoint 1 (Tier 1):** A guard with a list of known criminals (signature matching)
- **Checkpoint 2 (Tier 2):** An AI scanner that recognizes suspicious behavior patterns (deep learning)
- **Checkpoint 3 (Tier 3):** A hardened AI scanner that re-checks people Checkpoint 2 let through, to catch anyone wearing a disguise to fool the standard AI (adversarial evasion defense)

### Real-World Problem It Solves

Traditional IDS systems that use machine learning are vulnerable to **adversarial evasion attacks**. An attacker can take malicious network traffic and add tiny, carefully calculated perturbations to it, causing the ML model to misclassify it as benign. This project addresses this fundamental vulnerability by:

1. Using multiple detection layers (defense in depth)
2. Training models specifically to resist adversarial perturbations
3. Detecting when inputs have been adversarially modified
4. Using ensemble voting to reduce the impact of any single model being fooled

### Key Features

| Feature | Description |
|---------|-------------|
| Three-tier detection pipeline | Signature + ML + Adversarial defense, each tier configurable |
| Three ML architectures | DNN, 1D-CNN, LSTM with automatic best-model selection |
| Four adversarial attacks | FGSM, PGD, C&W (L2), DeepFool implementations |
| Three defense strategies | Adversarial training, input transformation (feature squeezing), ensemble voting |
| WGAN-GP module | Generates realistic synthetic attack traffic (currently commented out) |
| SMOTE class balancing | Handles the imbalanced nature of network traffic datasets |
| Mutual-information feature selection | Selects the top-k most informative features |
| Full evaluation suite | Accuracy, precision, recall, F1, FPR, FNR, AUC-ROC, confusion matrices, per-attack breakdowns |
| Streamlit dashboard | Interactive web UI with five analysis modes |
| Multi-dataset support | NSL-KDD, CICIDS2017, combined mode, and synthetic data |

### Target Users

- **Cybersecurity researchers** studying adversarial robustness in network security
- **Network administrators** who need robust intrusion detection
- **ML/AI students** learning about adversarial machine learning
- **BTech/MTech students** using this as a final year project

---

## 2. System Architecture

### High-Level Architecture Diagram

```
                            +------------------+
                            |  Network Traffic  |
                            |   (Raw Packets)   |
                            +--------+---------+
                                     |
                            +--------v---------+
                            |  PREPROCESSING    |
                            |  - Data Loading   |
                            |  - Cleaning       |
                            |  - Encoding       |
                            |  - Scaling        |
                            |  - Feature Select |
                            |  - SMOTE Balance  |
                            +--------+---------+
                                     |
                    +----------------+----------------+
                    |                                  |
           +--------v---------+              +--------v---------+
           |  RAW FEATURES     |              | NUMERIC FEATURES  |
           |  (dict format)    |              | (numpy arrays)    |
           +--------+---------+              +--------+---------+
                    |                                  |
           +--------v---------+              +--------v---------+
           |     TIER 1        |              |     TIER 2        |
           |  Signature-Based  |              |  ML Detection     |
           |  Pattern Matching |              |  (DNN/CNN/LSTM)   |
           +--------+---------+              +--------+---------+
                    |                                  |
            Match Found?                       Attack Detected?
           YES /    \ NO                      YES /        \ NO
            |        |                          |            |
       +----v--+  +--v---+               +-----v----+  +---v----+
       | ALERT |  | PASS |               | ALERT    |  | PASS   |
       | (Tier |  | TO   |               | (Tier 2) |  | TO     |
       |  1)   |  |TIER 2|               |          |  | TIER 3 |
       +-------+  +------+               +----------+  +---+----+
                                                            |
                                                  Evasion Caught?
                                                 YES /        \ NO
                                                  |              |
                                             +----v---+    +----v---+
                                             | ALERT  |    | BENIGN |
                                             |CRITICAL|    | (all   |
                                             |(Tier 3)|    | tiers  |
                                             +--------+    | agree) |
                                                  |        +--------+
                                             +----v-------------+
                                             |  ALERT MANAGER    |
                                             | - Priority Scoring|
                                             | - Logging         |
                                             | - Dashboard Feed  |
                                             +------------------+
```

### Data Flow Through the System

```
Step 1: DATA INGESTION
  Raw CSV data (NSL-KDD / CICIDS2017 / Synthetic)
       |
Step 2: PREPROCESSING PIPELINE
  Clean -> Encode Labels -> Encode Categoricals -> Split ->
  Scale -> Feature Select (Mutual Info) -> SMOTE Balance
       |
Step 3: TRAINING (offline)
  Preprocessed data -> Train DNN, CNN, LSTM -> Select best model
  Preprocessed data -> Adversarial Training (FGSM + PGD mix) -> Robust model
       |
Step 4: DETECTION (runtime)
  New traffic -> Tier 1 (signature) -> Tier 2 (ML) -> Tier 3 (robust ML)
       |
Step 5: EVALUATION
  Test data -> Generate adversarial samples -> Evaluate both tiers ->
  Per-class breakdown -> Tier comparisons -> Save JSON results
       |
Step 6: VISUALIZATION
  Results JSON -> Streamlit Dashboard -> Interactive Charts
```

### Component Interaction Map

```
+------------------+     +------------------+     +------------------+
|  src/utils/      |     | src/preprocessing|     | src/tier1_       |
|  config.py       |---->| data_loader.py   |     | signature/       |
|  logger.py       |     | preprocessor.py  |     | signature_       |
+------------------+     | feature_eng.py   |     | detector.py      |
        |                +------------------+     | signature_db.py  |
        |                        |                | pattern_matcher  |
        v                        v                +------------------+
+------------------+     +------------------+              |
| config/          |     | src/tier2_ml_    |              |
| config.yaml      |     | detection/       |              |
+------------------+     | models.py        |              |
                         | train.py         |              v
                         | ml_detector.py   |     +------------------+
                         | feature_extract  |     | src/integration/ |
                         +------------------+     | ids_pipeline.py  |<-- Orchestrator
                                |                 | alert_manager.py |
                                v                 +------------------+
                         +------------------+              |
                         | src/adversarial_ |              v
                         | attacks/         |     +------------------+
                         | fgsm.py          |     | src/evaluation/  |
                         | pgd.py           |     | evaluator.py     |
                         | cw_attack.py     |     | metrics.py       |
                         | deepfool.py      |     | visualizations   |
                         | attack_utils.py  |     +------------------+
                         +------------------+              |
                                |                          v
                                v                 +------------------+
                         +------------------+     | src/dashboard/   |
                         | src/tier3_       |     | app.py           |
                         | adversarial_     |     | components.py    |
                         | defense/         |     +------------------+
                         | adversarial_     |
                         |   training.py    |
                         | input_transform  |
                         | ensemble_defense |
                         | adversarial_     |
                         |   defense.py     |
                         +------------------+
```

---

## 3. Folder & File Structure

```
adversarial-robust-ids/
|
|-- main.py                              # CLI entry point - routes to train/evaluate/demo/dashboard
|-- config/
|   |-- config.yaml                      # ALL system configuration in one YAML file
|
|-- data/
|   |-- raw/                             # Place NSL-KDD/ or CICIDS2017/ datasets here
|   |-- processed/                       # Auto-generated preprocessed data
|   |-- adversarial/                     # Generated adversarial samples
|   |-- signatures/
|       |-- signatures.json              # Tier 1 signature rules database (30+ rules)
|
|-- src/
|   |-- __init__.py                      # Makes src a Python package
|   |
|   |-- utils/
|   |   |-- config.py                    # YAML config loader + path resolution
|   |   |-- logger.py                    # Logging setup (console + file)
|   |
|   |-- preprocessing/
|   |   |-- data_loader.py              # Load NSL-KDD, CICIDS2017, combined, or synthetic
|   |   |-- preprocessor.py            # Full pipeline: clean->encode->scale->select->balance
|   |   |-- feature_engineering.py     # (Minimal - mostly handled in preprocessor)
|   |
|   |-- tier1_signature/
|   |   |-- signature_detector.py       # Main Tier 1 engine - matches traffic against rules
|   |   |-- signature_database.py       # CRUD operations on the signature JSON database
|   |   |-- pattern_matcher.py          # Generic pattern matching algorithms
|   |
|   |-- tier2_ml_detection/
|   |   |-- models.py                   # DNN, CNN, LSTM model architectures (Keras)
|   |   |-- train.py                    # Training pipeline - trains all 3, picks best
|   |   |-- ml_detector.py             # Inference-time detector using trained model
|   |   |-- feature_extractor.py       # Reshapes data for DNN/CNN/LSTM input formats
|   |
|   |-- tier3_adversarial_defense/
|   |   |-- adversarial_training.py    # Training loop mixing clean + FGSM + PGD samples
|   |   |-- input_transformation.py    # Feature squeezing, bit-depth reduction
|   |   |-- ensemble_defense.py        # Soft voting across multiple models
|   |   |-- adversarial_defense.py     # Tier 3 main module combining all defenses
|   |
|   |-- adversarial_attacks/
|   |   |-- fgsm.py                     # Fast Gradient Sign Method attack
|   |   |-- pgd.py                      # Projected Gradient Descent attack
|   |   |-- cw_attack.py               # Carlini & Wagner L2 attack (uses ART library)
|   |   |-- deepfool.py                # DeepFool minimal perturbation (uses ART library)
|   |   |-- attack_utils.py            # PyTorch DNN wrapper + attack evaluation metrics
|   |
|   |-- gan_generator/                  # *** Currently COMMENTED OUT ***
|   |   |-- generator.py               # Generator network (latent noise -> fake traffic)
|   |   |-- discriminator.py           # Discriminator network (real vs fake)
|   |   |-- gan_model.py               # WGAN-GP wrapper
|   |   |-- train_gan.py               # WGAN-GP training loop with gradient penalty
|   |
|   |-- integration/
|   |   |-- ids_pipeline.py            # Three-tier pipeline orchestrator
|   |   |-- alert_manager.py           # Alert creation, priority scoring, logging
|   |
|   |-- evaluation/
|   |   |-- metrics.py                 # Accuracy, precision, recall, F1, FPR, FNR, AUC-ROC
|   |   |-- evaluator.py              # Full eval framework - per-tier, per-attack, comparisons
|   |   |-- visualizations.py         # Matplotlib/Seaborn plots (confusion matrix, ROC, etc.)
|   |
|   |-- dashboard/
|       |-- app.py                     # Streamlit main page with sidebar navigation
|       |-- components.py             # All dashboard render functions and chart builders
|
|-- evaluation_results/
|   |-- evaluation_results.json        # Combined results from last evaluation run
|
|-- models/                             # Auto-generated during training
|   |-- tier2/                          # DNN/CNN/LSTM .h5 files
|   |-- tier3/                          # Robust PyTorch model .pth files
|   |-- preprocessing/                  # Scaler, encoder, feature selector .pkl files
|   |-- gan/                            # Generator/discriminator checkpoints
|
|-- tests/
|   |-- conftest.py                    # Shared pytest fixtures (config, synthetic data)
|   |-- test_preprocessing.py          # Tests for data loading and preprocessing
|   |-- test_tier1.py                  # Tests for signature detection
|   |-- test_tier2.py                  # Tests for ML model building and inference
|   |-- test_tier3.py                  # Tests for adversarial defenses
|   |-- test_attacks.py               # Tests for adversarial attack implementations
|   |-- test_integration.py           # Tests for alert manager and pipeline
|   |-- test_performance.py           # Throughput and latency benchmarks
|   |-- test_gan.py                   # GAN tests (currently commented out)
|
|-- requirements.txt                   # Python dependencies with version constraints
|-- README.md                          # Project documentation
|-- TRAINING_AND_EVALUATION.md         # Training/evaluation guide
|-- docs_1/
|   |-- architecture.md               # Architecture documentation
|   |-- user_manual.md                # User manual
```

### Purpose of Each Important File

| File | Purpose |
|------|---------|
| `main.py` | Single entry point. Routes CLI arguments to train/evaluate/demo/dashboard functions |
| `config.yaml` | Central configuration: dataset paths, model hyperparameters, attack parameters, dashboard settings |
| `signatures.json` | 30+ hand-crafted rules for detecting known attacks (SYN flood, port scan, brute force, etc.) |
| `data_loader.py` | Loads multiple dataset formats, maps attack labels to 5 standard categories, generates synthetic data |
| `preprocessor.py` | 11-step pipeline from raw DataFrame to train/val/test numpy arrays |
| `models.py` | Three Keras model architectures with batch normalization and dropout |
| `attack_utils.py` | PyTorch DNN mirror of the Keras model (needed for gradient-based attacks) |
| `adversarial_training.py` | The core innovation -- trains models on a mix of clean and adversarial examples |
| `evaluator.py` | Comprehensive evaluation with gating logic (Tier 3 only sees Tier 2-flagged samples) |
| `ids_pipeline.py` | Orchestrates the full three-tier detection flow at runtime |
| `components.py` | ~900 lines of Streamlit dashboard components with Plotly charts |

---

## 4. Tech Stack Explanation

### Core ML Frameworks

| Technology | What It Is | Why Used Here | Alternatives Not Chosen |
|------------|-----------|---------------|------------------------|
| **TensorFlow/Keras** (2.13+) | Google's deep learning framework with high-level Keras API | Used for Tier 2 models (DNN, CNN, LSTM). Keras makes it easy to build, train, and save models with `.h5` format. Callbacks like EarlyStopping and ReduceLROnPlateau are built-in. | PyTorch could do this too, but Keras is faster for prototyping classification models. The project uses BOTH frameworks strategically. |
| **PyTorch** | Facebook's deep learning framework | Used for adversarial attacks (FGSM, PGD) and Tier 3 robust training. PyTorch's autograd system provides fine-grained gradient control needed for adversarial perturbation computation. Also used for GAN training. | TensorFlow can compute gradients too, but PyTorch's `requires_grad_()` and `.backward()` API is more natural for adversarial ML research. |
| **scikit-learn** (1.3+) | Classical ML library | Preprocessing (StandardScaler, LabelEncoder, train_test_split), feature selection (SelectKBest with mutual information), and metrics (accuracy, F1, confusion matrix, ROC). | Pandas alone could handle some preprocessing, but sklearn provides battle-tested, pipeline-compatible transformers. |
| **XGBoost** (1.7+) | Gradient boosted trees | Listed as dependency but not directly used in the active code. Likely reserved for future baseline comparisons. | -- |

### Data Handling

| Technology | Why Used |
|------------|---------|
| **pandas** (2.0+) | DataFrame operations for loading CSVs, column manipulation, one-hot encoding, data cleaning |
| **numpy** (1.24+) | Numeric array operations. All preprocessed data is stored as numpy arrays. Required by both TensorFlow and PyTorch. |
| **imbalanced-learn** (0.11+) | SMOTE implementation. Network traffic datasets are highly imbalanced (90%+ benign). SMOTE generates synthetic minority class samples. |

### Adversarial ML

| Technology | Why Used |
|------------|---------|
| **Adversarial Robustness Toolbox (ART)** (1.15+) | IBM's library provides C&W and DeepFool attack implementations. These are complex optimization-based attacks that would be difficult to implement from scratch correctly. FGSM and PGD are simpler and implemented manually. |

### Visualization & Dashboard

| Technology | Why Used |
|------------|---------|
| **Streamlit** (1.25+) | Rapid web dashboard development with Python. No frontend code needed. Provides widgets (file upload, selectbox), metrics cards, and layout management. |
| **Plotly** (5.15+) | Interactive charts in the dashboard. Supports hover tooltips, zooming, and grouped bar charts that Matplotlib cannot do interactively in a web context. |
| **matplotlib** + **seaborn** | Static publication-quality plots (confusion matrices, ROC curves). Used in the `visualizations.py` module for offline evaluation. |

### Infrastructure

| Technology | Why Used |
|------------|---------|
| **PyYAML** | Parse the `config.yaml` configuration file |
| **joblib** | Serialize/deserialize preprocessing artifacts (scaler, feature selector) as `.pkl` files |
| **pytest** | Unit and integration testing framework |
| **tqdm** | Progress bars during training (imported in `train.py`) |

### Why Two Deep Learning Frameworks?

This is a deliberate architectural decision:

1. **Keras/TensorFlow** excels at rapid model prototyping, training with callbacks, and model serialization (`.h5` files). It's used where you need a standard train-evaluate loop.

2. **PyTorch** excels at gradient manipulation, custom training loops, and research-style code. It's used where you need fine-grained control over gradients (adversarial attacks require computing `grad(loss, input)` rather than the usual `grad(loss, weights)`).

The `PyTorchDNN` class in `attack_utils.py` mirrors the Keras DNN architecture so both frameworks operate on equivalent model structures.

---

## 5. Code Deep Dive

### 5.1 `main.py` -- Entry Point

**What it does:** Routes CLI arguments to the appropriate function.

```python
# Key arguments:
#   --mode: train | evaluate | detect | dashboard | demo
#   --input: CSV file path (for detect mode)
#   --config: config YAML path (default: config/config.yaml)
#   --dataset: override dataset choice (NSL-KDD, CICIDS2017, combined, synthetic)
```

**Important functions:**

#### `demo(config)` (line 24-122)
Runs a quick demonstration without requiring a real dataset:
1. Generates 500 synthetic samples via `DataLoader.generate_synthetic()`
2. Runs the full preprocessing pipeline
3. Tests Tier 1 signature detection with a crafted attack sample and a benign sample
4. Trains a DNN for 5 epochs (quick check, not production training)
5. Tests FGSM adversarial attack generation
6. Prints summary of all components

**Design note:** The GAN section (lines 94-109) is commented out, indicating the GAN module was disabled in the current version.

#### `train(config, dataset_override)` (line 125-195)
Full training pipeline:
1. Loads real dataset or falls back to synthetic (5000 samples)
2. Preprocesses data via `DataPreprocessor.run_pipeline()`
3. Trains all three Tier 2 models (DNN, CNN, LSTM) via `Tier2Trainer`
4. Runs adversarial training for Tier 3 using `AdversarialTrainer`

**Key detail (lines 177-190):** Creates PyTorch DataLoaders from numpy arrays:
```python
train_dataset = TensorDataset(
    torch.FloatTensor(data['X_train']),    # Convert numpy -> PyTorch tensor
    torch.LongTensor(data['y_train'])
)
train_loader = TorchDataLoader(train_dataset, batch_size=128, shuffle=True)
```
This bridges the gap between the sklearn/numpy preprocessing pipeline and the PyTorch training loop.

#### `evaluate(config, dataset_override)` (line 198-245)
Runs the full evaluation framework which:
1. Loads and preprocesses data
2. Calls `SystemEvaluator.run_full_evaluation_both_tiers()` -- the most complex function in the project
3. Saves results to `evaluation_results/`

#### `dashboard(config)` (line 248-252)
Launches Streamlit as a subprocess:
```python
subprocess.run([sys.executable, '-m', 'streamlit', 'run', app_path])
```

---

### 5.2 `src/utils/config.py` -- Configuration Management

**What it does:** Loads YAML config and resolves file paths relative to project root.

```python
def get_project_root():
    """Walks up from this file's location to find the project root."""
    # This file is at: project_root/src/utils/config.py
    # dirname(dirname(dirname(abspath(__file__)))) = project_root
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

**Why this matters:** All paths in `config.yaml` are relative (e.g., `data/signatures/signatures.json`). The `resolve_path()` function converts them to absolute paths, making the project work regardless of the current working directory.

---

### 5.3 `src/utils/logger.py` -- Logging Setup

**What it does:** Creates a configured logger with timestamp format `2024-01-15 14:30:00 | IDS | INFO | message`.

**Key design choice:** The `if logger.handlers:` check prevents duplicate handlers when `setup_logger()` is called multiple times (a common Python logging pitfall).

---

### 5.4 `src/preprocessing/data_loader.py` -- Dataset Loading

**What it does:** Provides a unified interface to load three different datasets plus synthetic data.

#### Attack Category Mapping (CRITICAL for understanding the project)

The project normalizes ALL attack types into **5 standard categories**:

```
Category  | ID | NSL-KDD Examples              | CICIDS2017 Examples
----------|----|------------------------------ |----------------------------
Normal    | 0  | normal                        | BENIGN
DoS       | 1  | neptune, smurf, back, land    | DDoS, DoS Hulk, Heartbleed
Probe     | 2  | ipsweep, nmap, portsweep      | PortScan
R2L       | 3  | guess_passwd, ftp_write       | FTP-Patator, SSH-Patator, Bot
U2R       | 4  | buffer_overflow, rootkit      | Infiltration
```

This 5-class mapping is defined in:
- `NSL_KDD_ATTACK_MAP` (line 23-40): Maps 30+ specific attack names to categories
- `CICIDS_ATTACK_MAP` (line 43-70): Maps CICIDS labels to the same categories
- `CATEGORY_MAP` (line 73-75): Maps category names to integers

#### `load_nsl_kdd(data_dir)` (line 98-133)
- Reads `KDDTrain+.txt` and `KDDTest+.txt` (headerless CSVs)
- Assigns column names from `NSL_KDD_COLUMNS` (41 features + label + difficulty)
- Drops the `difficulty` column
- Maps attack names to categories

#### `load_cicids2017(data_dir)` (line 135-174)
- Reads ALL `.csv` files in the directory (CICIDS comes as multiple day-CSVs)
- Strips whitespace from column names (CICIDS CSVs have trailing spaces)
- Maps labels to categories; unmapped labels default to 'DoS'
- Renames 'Label' to 'label' for consistency

#### `load_combined(config)` (line 176-222)
Combines both datasets by:
1. Loading each independently
2. Keeping only numeric columns (categorical columns differ between datasets)
3. Adding missing columns with value 0
4. Concatenating into a single DataFrame

#### `generate_synthetic(n_samples, n_features, random_seed)` (line 224-257)
Creates fake data matching NSL-KDD structure:
- 60% Normal, 20% DoS, 10% Probe, 6% R2L, 4% U2R (realistic class distribution)
- Random categorical features (protocols, services, flags)
- Random positive numeric features

---

### 5.5 `src/preprocessing/preprocessor.py` -- The Preprocessing Pipeline

**What it does:** Transforms raw DataFrames into train/val/test numpy arrays through an 11-step pipeline.

This is one of the most important files because every other component depends on its output.

#### The 11-Step Pipeline (`run_pipeline`, line 150-214)

```
Step  1: clean_data()       -> Handle missing values, infinities, duplicates
Step  2: encode_labels()    -> Create binary (Normal/Attack) and multiclass (5-class) labels
Step  3: Select label column based on label_type parameter
Step  4: Separate features from labels
Step  5: encode_categorical() -> One-hot encode string columns (protocol_type, service, flag)
Step  6: Get feature names, convert to numpy float32
Step  7: split_data()       -> 70% train / 15% validation / 15% test
Step  8: scale_features()   -> StandardScaler (fit on train, transform all)
Step  9: select_features()  -> SelectKBest with mutual_info_classif, top-k features
Step 10: handle_imbalance() -> SMOTE on training set only
Step 11: Save artifacts (scaler, encoder, feature_selector as .pkl files)
```

**Line-by-line explanation of critical methods:**

#### `clean_data(df)` (line 29-48)
```python
df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
# Why: CICIDS2017 contains inf values in Flow Bytes/s when duration is 0

method = self.config['preprocessing']['handle_missing']
if method == 'median':
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
# Why median over mean: Median is robust to outliers (network data has extreme values)

df.drop_duplicates(inplace=True)
# Why: Duplicate rows add no information and slow training
```

#### `encode_labels(df)` (line 50-67)
```python
df['label_binary'] = (df['attack_category'] != 'Normal').astype(int)
# 0 = Normal, 1 = Attack (any type)

df['label_multiclass'] = df['attack_category'].map(CATEGORY_MAP)
# Normal=0, DoS=1, Probe=2, R2L=3, U2R=4
```

#### `scale_features(X_train, X_val, X_test)` (line 86-98)
```python
X_train_scaled = self.scaler.fit_transform(X_train)   # Fit AND transform on training
X_val_scaled = self.scaler.transform(X_val)            # Only transform on val
X_test_scaled = self.scaler.transform(X_test)           # Only transform on test
# CRITICAL: Never fit on val/test -- this would cause data leakage
```

#### `select_features(X_train, y_train, feature_names, k)` (line 100-111)
```python
self.feature_selector = SelectKBest(
    score_func=mutual_info_classif, k=k   # Mutual information measures
)                                           # non-linear dependencies
X_train_selected = self.feature_selector.fit_transform(X_train, y_train)
```
**Why mutual information?** Unlike correlation (which only captures linear relationships), mutual information captures ANY statistical dependency between features and labels. This is crucial because network attack patterns involve complex non-linear relationships.

#### `handle_imbalance(X_train, y_train)` (line 113-125)
```python
class_counts = np.bincount(y_train.astype(int))
min_samples = class_counts[class_counts > 0].min()
if min_samples < 2:
    return X_train, y_train           # Can't do SMOTE with < 2 samples
k = min(3, min_samples - 1)           # SMOTE needs k_neighbors < min_samples
smote = SMOTE(random_state=42, k_neighbors=max(1, k))
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
```
**Why SMOTE?** Network traffic is extremely imbalanced. In NSL-KDD, U2R attacks are < 0.1% of data. Without SMOTE, the model would learn to always predict "Normal" and still get 90%+ accuracy while missing all attacks.

#### `split_data(X, y)` (line 127-148)
```python
# First: 70% train, 30% temp
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=seed, stratify=stratify_y
)
# Second: 50/50 split of temp = 15% val + 15% test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=seed, stratify=stratify_temp
)
```
**Stratification guard:** If any class has < 4 samples, stratification is disabled to avoid errors. This is an important edge case for U2R attacks which are very rare.

---

### 5.6 `src/tier1_signature/signature_detector.py` -- Signature-Based Detection

**What it does:** Matches network traffic samples against a database of known attack patterns.

#### The Matching Algorithm (`_match_single_signature`, line 21-56)

```python
def _match_single_signature(self, sample, signature, threshold=0.8):
    conditions = signature.get('conditions', {})
    match_count = 0
    total_conditions = len(conditions)

    for feature, rule in conditions.items():
        sample_value = sample.get(feature)
        if sample_value is None:
            continue                          # Missing feature = skip, don't fail

        if isinstance(rule, dict):            # Range-based: {"min": 100, "max": 500}
            matched = True
            if 'min' in rule and sample_value < rule['min']:
                matched = False
            if 'max' in rule and sample_value > rule['max']:
                matched = False
            if matched:
                match_count += 1
        elif isinstance(rule, list):          # Value-in-list: [80, 443, 8080]
            if sample_value in rule:
                match_count += 1
        else:                                 # Exact match: "TCP"
            if sample_value == rule:
                match_count += 1

    match_ratio = match_count / total_conditions if total_conditions > 0 else 0
    return match_ratio >= threshold           # Default: 80% of conditions must match
```

**Design pattern:** Threshold-based fuzzy matching (default 80%). This means a signature can match even if not ALL conditions are met, which is important because:
- Real traffic may not have all fields populated
- Network conditions vary slightly across environments

#### `detect(traffic_sample)` (line 58-118)
Iterates through ALL signature categories and nested rules. The signature database has two structures:
1. **Flat:** `"dos_attacks": [list of signatures]`
2. **Nested:** `"nsl_kdd_rules": {"dos": [sigs], "probe": [sigs]}`

The function handles both with an `isinstance(sigs, dict)` check.

**Return format:**
```python
{
    'is_attack': True,
    'attack_type': 'SYN Flood',
    'attack_category': 'dos_attacks',
    'signature_id': 'DOS001',
    'severity': 'HIGH',
    'confidence': 'CERTAIN',    # Always CERTAIN for signature matches
    'tier': 1,
    'detection_time_ms': 0.05
}
```

---

### 5.7 `src/tier1_signature/signature_database.py` -- Signature DB Management

**What it does:** CRUD operations on the JSON signature database.

Key methods:
- `get_all_categories()`: Returns top-level category names
- `get_signatures_for_category(category)`: Handles both flat and nested structures
- `add_signature(category, signature)`: Validates and adds a new rule
- `validate_signature(signature)`: Checks required fields: id, name, severity, conditions
- `get_total_count()`: Counts all signatures across all categories
- `save()`: Writes back to JSON file

---

### 5.8 `src/tier1_signature/pattern_matcher.py` -- Pattern Matching

**What it does:** Generic pattern matching algorithm, similar to `signature_detector.py` but as a standalone utility.

Same three matching modes: range-based, list membership, exact match. Adds a `match_batch()` method for processing multiple samples against all signatures.

---

### 5.9 `data/signatures/signatures.json` -- The Signature Database

Contains **30+ hand-crafted detection rules** across these categories:

| Category | Rules | Examples |
|----------|-------|---------|
| `dos_attacks` | 3 | SYN Flood, UDP Flood, HTTP Flood (Slowloris) |
| `port_scan` | 1 | TCP Port Scan |
| `brute_force` | 2 | SSH Brute Force, FTP Brute Force |
| `web_attacks` | 2 | SQL Injection Attempt, XSS Attempt |
| `botnet` | 1 | Botnet C2 Communication |
| `nsl_kdd_rules.dos` | 3 | SYN Flood, Smurf Attack, Neptune Attack |
| `nsl_kdd_rules.probe` | 2 | Port Sweep, Satan Probe |
| `nsl_kdd_rules.r2l` | 1 | Guess Password |
| `nsl_kdd_rules.u2r` | 1 | Buffer Overflow |
| `cicids_rules.dos` | 6 | DDoS, DoS Hulk, GoldenEye, Slowloris, Slowhttptest, Heartbleed |
| `cicids_rules.probe` | 2 | Port Scan, Slow Port Scan |
| `cicids_rules.r2l` | 6 | FTP-Patator, SSH-Patator, Web Brute Force, XSS, SQL Injection, Botnet C2 |
| `cicids_rules.u2r` | 2 | Infiltration, Data Exfiltration |

**Example rule (SYN Flood):**
```json
{
    "id": "DOS001",
    "name": "SYN Flood",
    "description": "High volume of SYN packets without completion",
    "severity": "HIGH",
    "conditions": {
        "protocol": "TCP",              // Exact match
        "syn_flag_count": {"min": 100}, // Must be >= 100
        "ack_flag_count": {"max": 5},   // Must be <= 5
        "flow_duration": {"max": 1000}  // Must be <= 1000ms
    }
}
```

**Logic:** A SYN flood sends many TCP SYN packets (initiating connections) without completing the three-way handshake (low ACK count), in a short duration.

---

### 5.10 `src/tier2_ml_detection/models.py` -- Neural Network Architectures

**What it does:** Defines three Keras model architectures for traffic classification.

#### DNN Architecture (`build_dnn`, line 10-42)
```
Input (n_features)
    |
Dense(256, ReLU) -> BatchNorm -> Dropout(0.3)
    |
Dense(128, ReLU) -> BatchNorm -> Dropout(0.3)
    |
Dense(64, ReLU)  -> BatchNorm -> Dropout(0.3)
    |
Dense(32, ReLU)
    |
Dense(n_classes, Softmax)    [or Dense(1, Sigmoid) for binary]
```

**Why this architecture?**
- **Decreasing layer sizes** (256 -> 128 -> 64 -> 32): Progressively compresses the feature space, forcing the network to learn increasingly abstract representations.
- **BatchNormalization after each Dense**: Stabilizes training by normalizing activations to have mean=0, std=1. Allows higher learning rates.
- **Dropout(0.3)**: Randomly zeros 30% of neurons during training, preventing overfitting. Critical for tabular data where overfitting is common.
- **ReLU activation**: `max(0, x)`. Simple, fast, avoids vanishing gradient problem.
- **Softmax output**: Converts raw logits to a probability distribution over classes.

#### CNN Architecture (`build_cnn`, line 45-75)
```
Input (n_features, 1)        <- 1D: treats features as a sequence
    |
Conv1D(64, kernel=3, same) -> BatchNorm -> MaxPool(2)
    |
Conv1D(128, kernel=3, same) -> BatchNorm -> MaxPool(2)
    |
Conv1D(256, kernel=3, same) -> BatchNorm
    |
Flatten()
    |
Dense(128, ReLU) -> Dropout(0.3) -> Dense(64, ReLU) -> Dense(output)
```

**Why 1D-CNN for network traffic?** Features are arranged in a fixed order (e.g., duration, bytes, packets, flags). Conv1D filters can detect local patterns like "high packet count WITH low byte count" (a signature of certain attacks) by sliding a window across adjacent features.

#### LSTM Architecture (`build_lstm`, line 78-100)
```
Input (1, n_features)        <- 1 timestep of n_features
    |
LSTM(128, return_sequences=True)  -> Dropout(0.3)
    |
LSTM(64, return_sequences=False)  -> Dropout(0.3)
    |
Dense(32, ReLU) -> Dense(output)
```

**Why LSTM for network traffic?** While this uses single-timestep input (making LSTM somewhat redundant here), the architecture is designed for future extension to sequential flow analysis where multiple packets form a time series.

#### Training Callbacks (`get_training_callbacks`, line 103-109)
```python
EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
# Stops training if validation loss doesn't improve for 10 epochs

ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
# Halves the learning rate when val_loss plateaus for 5 epochs

ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True)
# Saves the model weights only when val_accuracy improves
```

---

### 5.11 `src/tier2_ml_detection/train.py` -- Training Pipeline

**What it does:** Trains all three models and selects the best one.

#### `train_all_models(data_dict)` (line 68-99)

```python
for model_type in ['DNN', 'CNN', 'LSTM']:
    result = self.train_model(model_type, X_train, y_train, X_val, y_val, n_classes)
    results[model_type] = result

# Find best model by validation accuracy
best_type = max(results, key=lambda k: results[k]['val_accuracy'])
best_model = results[best_type]['model']
best_model.save(best_path)
```

**Key detail:** The `FeatureExtractor` handles reshaping for each model type:
- DNN: `(samples, features)` -- no change needed
- CNN: `(samples, features, 1)` -- add channel dimension
- LSTM: `(samples, 1, features)` -- single timestep

---

### 5.12 `src/tier2_ml_detection/ml_detector.py` -- Inference Module

**What it does:** Loads a trained Keras model and classifies new traffic samples.

**Key logic (`detect`, line 30-71):**
```python
probabilities = self.model.predict(input_data, verbose=0)[0]

if len(probabilities.shape) == 0:     # Binary sigmoid output
    confidence = float(probabilities)
    is_attack = confidence >= self.threshold
else:                                  # Multi-class softmax output
    predicted_class = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_class])
    is_attack = predicted_class != 0 and confidence >= self.threshold
```

**Important:** The `confidence_threshold` (default 0.5) means the model must be at least 50% confident an input is a specific attack class to flag it. This reduces false positives.

---

### 5.13 `src/tier2_ml_detection/feature_extractor.py` -- Input Reshaping

**What it does:** Reshapes numpy arrays for different model architectures.

```python
DNN:  (10, 35)    -> (10, 35)       # No change
CNN:  (10, 35)    -> (10, 35, 1)    # Add channel dimension
LSTM: (10, 35)    -> (10, 1, 35)    # Add timestep dimension
```

Also handles single-sample inputs by adding a batch dimension: `(35,) -> (1, 35)`.

---

### 5.14 `src/adversarial_attacks/fgsm.py` -- Fast Gradient Sign Method

**What it does:** Implements the FGSM adversarial attack (Goodfellow et al., 2014).

**The algorithm in plain English:**
1. Take an input `x` and its true label `y`
2. Compute the loss (how wrong the model is)
3. Compute the gradient of the loss with respect to the input (not the weights!)
4. Take the SIGN of each gradient element (+1 or -1)
5. Multiply by epsilon (perturbation magnitude)
6. Add this perturbation to the original input

**Mathematical formula:**
```
x_adv = x + epsilon * sign(gradient_of_loss_with_respect_to_x)
```

**Line-by-line:**
```python
def fgsm_attack(model, x, y, epsilon=0.1):
    x_adv = x.clone().detach().requires_grad_(True)
    # Clone: don't modify original
    # Detach: remove from computation graph
    # requires_grad_(True): track gradients w.r.t. this input

    output = model(x_adv)                    # Forward pass
    loss = F.cross_entropy(output, y)        # Compute loss

    loss.backward()                          # Backprop -- computes d(loss)/d(x_adv)

    perturbation = epsilon * x_adv.grad.sign()  # Sign of gradient * epsilon

    x_adv = x + perturbation                # Apply perturbation to ORIGINAL x

    x_adv = torch.clamp(x_adv, 0, 1)       # Keep values in valid range [0,1]

    return x_adv.detach()                    # Detach from computation graph
```

**Why FGSM works:** The gradient tells us which direction to change each feature to INCREASE the loss (make the model more wrong). By moving in that direction by a fixed epsilon, we create a slightly modified input that the model is more likely to misclassify.

---

### 5.15 `src/adversarial_attacks/pgd.py` -- Projected Gradient Descent

**What it does:** Implements the PGD attack (Madry et al., 2018). PGD is an iterative version of FGSM -- it's stronger but slower.

**The algorithm:**
1. Optionally start with a random perturbation within the epsilon ball
2. For each iteration:
   a. Compute gradient of loss w.r.t. input
   b. Take a small step (alpha) in the gradient direction
   c. **Project** back into the epsilon-ball around the original input

```python
for _ in range(num_iterations):
    x_adv.requires_grad_(True)
    output = model(x_adv)
    loss = F.cross_entropy(output, y)
    loss.backward()
    grad_sign = x_adv.grad.sign()

    x_adv = x_adv.detach() + alpha * grad_sign       # Step

    perturbation = torch.clamp(x_adv - x, -epsilon, epsilon)  # Project
    x_adv = torch.clamp(x + perturbation, 0, 1)               # Clip to [0,1]
```

**Why PGD is stronger than FGSM:**
- FGSM takes ONE big step. It might overshoot the optimal perturbation.
- PGD takes MANY small steps, iteratively refining the perturbation.
- PGD is the "gold standard" for evaluating adversarial robustness.

---

### 5.16 `src/adversarial_attacks/cw_attack.py` -- Carlini & Wagner L2

**What it does:** Wraps the ART library's C&W attack implementation.

**How C&W differs from FGSM/PGD:**
- FGSM/PGD: Constrain the L-infinity norm (max perturbation per feature)
- C&W: Minimizes the L2 norm (total Euclidean distance) while ensuring misclassification
- C&W uses optimization (Adam) rather than gradient sign

```python
art_classifier = PyTorchClassifier(
    model=model, loss=criterion, optimizer=optimizer,
    input_shape=input_shape, nb_classes=num_classes,
    clip_values=(0.0, 1.0)
)

attack = CarliniL2Method(
    classifier=art_classifier,
    confidence=confidence,      # How confident the misclassification should be
    max_iter=max_iter,          # Max optimization steps
    learning_rate=learning_rate,
    binary_search_steps=5,      # Binary search for optimal constant c
    initial_const=0.01
)
```

**Fallback:** If ART is not installed, returns the original inputs unchanged.

---

### 5.17 `src/adversarial_attacks/deepfool.py` -- DeepFool Attack

**What it does:** Finds the MINIMAL perturbation to cross a decision boundary.

**Intuition:** DeepFool iteratively finds the closest decision boundary to the input and pushes the input just past it. It produces the smallest possible perturbation that causes misclassification.

Uses ART's `DeepFool` implementation with the same PyTorchClassifier wrapper as C&W.

---

### 5.18 `src/adversarial_attacks/attack_utils.py` -- PyTorch DNN + Utilities

#### `PyTorchDNN` (line 6-23)
A PyTorch mirror of the Keras DNN:
```python
self.net = nn.Sequential(
    nn.Linear(input_dim, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.3),
    nn.Linear(256, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.3),
    nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.3),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, num_classes)    # No softmax -- PyTorch cross_entropy includes it
)
```

**Key difference from Keras version:** No Softmax at the output. PyTorch's `F.cross_entropy` expects raw logits (it applies LogSoftmax internally).

#### `evaluate_attack(model, x_clean, x_adv, y_true)` (line 26-80)
Computes:
- **Attack success rate:** % of correctly classified samples that become misclassified
- **Average L2 perturbation:** Euclidean distance between original and adversarial
- **Average L-infinity perturbation:** Maximum change to any single feature

#### `generate_mixed_adversarial_dataset(model, x, y, config)` (line 83-126)
Creates a mixed adversarial dataset:
- 30% FGSM perturbed
- 30% PGD perturbed
- 20% C&W (placeholder -- not actually generated for speed)
- 20% DeepFool (placeholder)

---

### 5.19 `src/tier3_adversarial_defense/adversarial_training.py` -- The Core Defense

**What it does:** This is the heart of the project's contribution. It trains a model to be robust against adversarial attacks by training on a MIX of clean and adversarial samples.

#### `train_epoch(dataloader)` (line 29-85)

For each batch:
```python
# 1. Generate adversarial examples ON-THE-FLY
self.model.eval()                              # Switch to eval mode for attack generation
x_fgsm = fgsm_attack(self.model, x_batch, y_batch, epsilon=...)
x_pgd = pgd_attack(self.model, x_batch, y_batch, epsilon=..., num_iterations=10)
self.model.train()                             # Switch back to training mode

# 2. Mix: 40% clean + 30% FGSM + 30% PGD
batch_size = x_batch.size(0)
clean_size = int(0.4 * batch_size)
fgsm_size = int(0.3 * batch_size)

x_mixed = torch.cat([
    x_batch[:clean_size],                       # Clean samples
    x_fgsm[clean_size:clean_size + fgsm_size],  # FGSM adversarial samples
    x_pgd[clean_size + fgsm_size:]              # PGD adversarial samples
])
y_mixed = torch.cat([...])                      # Same labels for all

# 3. Standard training step on mixed data
output = self.model(x_mixed)
loss = F.cross_entropy(output, y_mixed)
loss.backward()
self.optimizer.step()
```

**Why this works:** By training on adversarial examples, the model learns to classify correctly EVEN when inputs are perturbed. The model's decision boundary becomes smoother and more robust.

**Key design choices:**
- **40/30/30 split:** More clean samples than any single attack type ensures the model doesn't lose clean accuracy while gaining robustness.
- **On-the-fly generation:** Adversarial examples are generated DURING training (not pre-computed), so they always target the model's current weaknesses.
- **Both FGSM and PGD:** FGSM is fast but weaker; PGD is slow but stronger. Using both provides diverse adversarial training signal.

#### `train(train_loader, val_loader, epochs)` (line 105-125)
Standard training loop with best-model saving:
```python
for epoch in range(epochs):
    train_loss, train_acc = self.train_epoch(train_loader)
    val_loss, val_acc = self.evaluate(val_loader)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(self.model.state_dict(), save_path)
```

---

### 5.20 `src/tier3_adversarial_defense/input_transformation.py` -- Feature Squeezing

**What it does:** Removes fine-grained adversarial perturbations by reducing input precision.

#### `bit_depth_reduction(x, depth=4)` (line 5-13)
```python
levels = 2 ** depth          # depth=4 -> 16 levels
x_transformed = np.round(x * levels) / levels
return np.clip(x_transformed, 0, 1)
```
**Intuition:** Adversarial perturbations are often very small (e.g., 0.001). By rounding to 16 discrete levels, we destroy these tiny perturbations while preserving the overall feature values.

Example: `0.743` -> `round(0.743 * 16) / 16` = `round(11.888) / 16` = `12/16` = `0.75`

#### `gaussian_smoothing(x, sigma=0.1)` (line 16-22)
Adds random noise to mask the carefully crafted adversarial perturbation. The key insight is that adversarial perturbations are brittle -- small random changes can neutralize them.

#### `feature_squeezing(x, bit_depth=4)` (line 25-32)
Combines transformations. Currently only uses bit-depth reduction.

---

### 5.21 `src/tier3_adversarial_defense/ensemble_defense.py` -- Ensemble Voting

#### `ModelWrapper` (line 6-20)
Provides a unified `predict()` interface for both Keras and PyTorch models:
```python
if self.framework == 'keras':
    return self.model.predict(x, verbose=0)
else:  # pytorch
    logits = self.model(x_tensor)
    return torch.softmax(logits, dim=1).numpy()
```

#### `EnsembleDefense.predict(x)` (line 38-74)
Soft voting ensemble:
```python
# 1. Get probability distributions from each model
all_probs = [model.predict(x) for model in self.models]

# 2. Average probabilities (soft voting)
avg_probs = np.mean(all_probs, axis=0)

# 3. Final prediction = argmax of averaged probabilities
predictions = np.argmax(avg_probs, axis=1)
confidence = np.max(avg_probs, axis=1)

# 4. Agreement score: what fraction of models agree on the prediction
```

**Why ensemble helps against adversarial attacks:** Different models make different errors on adversarial inputs. An adversarial example crafted to fool Model A is unlikely to also fool Models B and C. By averaging their predictions, the ensemble is more robust than any individual model.

---

### 5.22 `src/tier3_adversarial_defense/adversarial_defense.py` -- Tier 3 Main Module

**What it does:** Combines adversarial detection and robust classification.

#### `detect_adversarial(x)` (line 22-49)
Uses feature squeezing to DETECT adversarial inputs:
```python
# 1. Get prediction on original input
pred_original = self.robust_model.predict(x)

# 2. Get prediction on squeezed input
x_squeezed = feature_squeezing(x)
pred_squeezed = self.robust_model.predict(x_squeezed)

# 3. Compare: large difference = adversarial
distance = np.abs(pred_original - pred_squeezed).sum()
is_adversarial = distance > self.threshold
```

**Why this works:** For clean inputs, squeezing barely changes the prediction (the model is confident). For adversarial inputs, squeezing destroys the carefully crafted perturbation, causing a very different prediction. The L1 distance between the two predictions reveals this.

#### `detect_and_classify(x)` (line 51-92)
The full Tier 3 pipeline:
1. Detect if adversarial using feature squeezing
2. Classify using ensemble voting
3. Assign severity based on adversarial detection + confidence + agreement

---

### 5.23 `src/gan_generator/` -- WGAN-GP Module (Currently Commented Out)

All four files (`generator.py`, `discriminator.py`, `gan_model.py`, `train_gan.py`) have their code entirely commented out. Here's what they would do:

#### Generator
```
Latent noise z (100-dim) -> Linear(128) -> LeakyReLU
  -> Linear(256) -> BatchNorm -> LeakyReLU
  -> Linear(512) -> BatchNorm -> LeakyReLU
  -> Linear(output_dim) -> Tanh
```
Generates synthetic network traffic features from random noise.

#### Discriminator
```
Input features -> Linear(512) -> LeakyReLU -> Dropout
  -> Linear(256) -> LeakyReLU -> Dropout
  -> Linear(1)   [No Sigmoid -- WGAN uses raw scores]
```

#### WGAN-GP Training
The key innovation over vanilla GAN:
- **Wasserstein distance** instead of JS divergence (more stable training)
- **Gradient penalty** instead of weight clipping (enforces Lipschitz constraint)

```python
def gradient_penalty(self, real_data, fake_data):
    alpha = torch.rand(batch_size, 1)     # Random interpolation weight
    interpolated = alpha * real_data + (1 - alpha) * fake_data
    disc_output = self.disc(interpolated)
    gradients = torch.autograd.grad(outputs=disc_output, inputs=interpolated, ...)
    penalty = ((gradients.norm(2) - 1) ** 2).mean()  # Penalty if gradient norm != 1
```

**Why commented out?** Likely due to training instability or computational cost during development. The GAN module is designed for data augmentation (generating more attack samples) but isn't critical for the core IDS functionality.

---

### 5.24 `src/integration/ids_pipeline.py` -- The Pipeline Orchestrator

**What it does:** Coordinates all three tiers into a single detection flow.

#### `__init__` (line 23-33)
Initializes all three tiers with graceful degradation:
```python
self._init_tier1()    # Load signature database
self._init_tier2()    # Load Keras model (if .h5 exists)
self._init_tier3()    # Load PyTorch model (if .pth exists)
```
Each `_init_tierX()` method catches exceptions and logs warnings instead of crashing. The system works with ANY subset of tiers enabled.

#### `_init_tier3()` (line 65-103)
The most complex initialization -- it infers model dimensions from the saved state dict:
```python
state = torch.load(robust_path, map_location='cpu')
first_key = list(state.keys())[0]          # 'net.0.weight'
input_dim = state[first_key].shape[1]      # Infer input dimension from first layer
last_key = list(state.keys())[-1]          # 'net.12.bias'
num_classes = state[last_key].shape[0]     # Infer output dimension from last layer
```

#### `detect(traffic_sample)` (line 105-189)
The main detection flow:
```
IF Tier 1 enabled AND input is a dict:
    result = tier1.detect(traffic_sample)
    IF match found:
        RETURN Alert (Tier 1, CERTAIN confidence)

IF Tier 2 enabled AND input is numpy array:
    result = tier2.detect(features)
    IF attack detected:
        RETURN Alert (Tier 2, HIGH/MEDIUM based on confidence)

    # Tier 2 says benign — but might be adversarial evasion
    IF Tier 3 enabled:
        result = tier3.detect_and_classify(features)
        IF adversarial detected OR reclassified as attack:
            RETURN Alert (Tier 3, CRITICAL if adversarial, HIGH otherwise)

    # All tiers agree: benign
    RETURN Benign (confirmed safe by all active tiers)

RETURN Benign (only Tier 1 available, no match)
```

---

### 5.25 `src/integration/alert_manager.py` -- Alert Management

**What it does:** Creates structured alerts with priority scoring and file logging.

#### Priority Scoring (`_calculate_priority`, line 46-56)
```
Priority 1: Adversarial detected (any tier) OR Tier 1 CRITICAL
Priority 2: HIGH severity
Priority 3: MEDIUM severity
Priority 4: Everything else
```

#### Alert Format
```python
{
    'alert_id': 'a1b2c3d4',      # 8-char UUID
    'timestamp': '2024-01-15T14:30:00',
    'tier': 1,
    'attack_type': 'SYN Flood',
    'severity': 'HIGH',
    'confidence': 1.0,
    'is_adversarial': False,
    'priority': 2,
    'total_time_ms': 0.23
}
```

Alerts are logged to `logs/alerts.log` as JSON lines.

---

### 5.26 `src/evaluation/metrics.py` -- Classification Metrics

#### `compute_all_metrics(y_true, y_pred, y_probs)` (line 11-66)
Computes:
- **Accuracy:** (TP + TN) / Total
- **Precision:** TP / (TP + FP) -- "Of all predicted attacks, how many are real?"
- **Recall:** TP / (TP + FN) -- "Of all real attacks, how many did we catch?"
- **F1-Score:** Harmonic mean of precision and recall
- **FPR (False Positive Rate):** FP / (FP + TN) -- "How often do we cry wolf?"
- **FNR (False Negative Rate):** FN / (FN + TP) -- "How often do we miss attacks?"
- **AUC-ROC:** Area under the ROC curve (probability ranking quality)

**Multi-class handling:** Computes per-class FPR/FNR using the one-vs-rest approach:
```python
for i in range(n_classes):
    tp_i = cm[i, i]                           # True positives for class i
    fn_i = cm[i, :].sum() - tp_i              # False negatives
    fp_i = cm[:, i].sum() - tp_i              # False positives
    tn_i = cm.sum() - tp_i - fn_i - fp_i      # True negatives
```

#### `compute_robust_accuracy(y_true, y_pred_clean, y_pred_adv)` (line 114-132)
Compares clean vs adversarial performance:
```python
{
    'clean_accuracy': 0.99,
    'robust_accuracy': 0.36,          # Under attack
    'accuracy_drop': 0.63,            # How much accuracy drops
    'robustness_ratio': 0.367         # robust/clean (1.0 = perfectly robust)
}
```

---

### 5.27 `src/evaluation/evaluator.py` -- The Evaluation Engine

This is the **most complex file** in the project (635 lines). It orchestrates the full evaluation.

#### `run_full_evaluation_both_tiers(X_test, y_test, adv_sample_cap=5000)` (line 102-354)

Step-by-step:

**Step 1: Stratified Subsampling** (lines 128-153)
If the test set is > 5000 samples, creates a stratified subset for adversarial evaluation (generating adversarial examples is expensive).

**Step 2: Tier 1 Evaluation** (lines 155-160)
Reports signature database coverage statistics (can't run signatures on preprocessed numeric data).

**Step 3-4: Load Models** (lines 162-194)
Loads Tier 2 (Keras `.h5`) and Tier 3 (PyTorch `.pth`) models.

**Step 5: Generate Adversarial Examples** (lines 196-227)
Uses the Tier 3 PyTorch model as the "surrogate" for generating FGSM and PGD adversarial examples.

**Step 6: Evaluate Tier 2** (lines 229-267)
Evaluates the Keras DNN on:
- Clean data (full test set)
- FGSM adversarial data (subset)
- PGD adversarial data (subset)
Plus per-class breakdowns for each.

**Step 7: Evaluate Tier 3 with Gating** (lines 269-346)
```python
# KEY DESIGN: Tier 3 ONLY evaluates samples Tier 2 classifies as benign
t2_full_preds = np.argmax(tier2_keras.predict(X_test), axis=1)
benign_mask_full = (t2_full_preds == 0)     # Tier 2 says normal
X_test_t3 = X_test[benign_mask_full]        # Only these go to Tier 3
```
This matches the real pipeline behavior where Tier 3 catches adversarial evasion attacks that fooled Tier 2 into classifying them as benign.

**Step 8: Tier Comparisons** (lines 348-493)
Builds comparison tables between Tier 1+2 and Tier 1+2+3 configurations.

---

### 5.28 `src/evaluation/visualizations.py` -- Plotting Functions

Provides six static plot types:
1. **Confusion Matrix:** Heatmap using seaborn
2. **ROC Curves:** Per-class ROC curves with AUC scores
3. **Epsilon Sensitivity:** Accuracy vs perturbation magnitude
4. **Tier Breakdown:** Pie chart of detections per tier
5. **Training History:** Loss and accuracy curves
6. **Baseline Comparison:** Bar chart comparing system configurations
7. **Feature Importance:** Horizontal bar chart of top-k features

All plots use the Agg backend (non-interactive) and can save to files.

---

### 5.29 `src/dashboard/app.py` -- Streamlit Dashboard

**What it does:** Main Streamlit page with sidebar navigation.

Five modes:
1. **Model Performance:** Overall Tier 2 vs Tier 3 comparison
2. **Per-Tier Results:** Separate metrics for each tier
3. **Tier Comparison:** Tier 1+2 vs Tier 1+2+3
4. **Per-Attack Analysis:** Per-attack-type (DoS, Probe, etc.) charts
5. **Batch Analysis:** Live inference on uploaded CSV files

---

### 5.30 `src/dashboard/components.py` -- Dashboard Components

This 937-line file contains all the dashboard rendering logic.

#### `render_metric_row()` (line 36-67)
Top KPI cards showing:
- Tier 2 Clean Accuracy
- Tier 3 Clean Accuracy
- Tier 2 Robust (PGD)
- Tier 3 Robust (PGD)
- Tier 3 AUC-ROC

#### `render_batch_analysis()` (line 566-656)
Live inference pipeline:
1. User uploads a CICIDS-format CSV
2. Preprocessing: scale with saved scaler, select features with saved selector
3. Run Tier 2 (Keras) and Tier 3 (PyTorch) on clean data
4. Generate FGSM and PGD adversarial examples (capped at 2000 samples)
5. Run both models on adversarial data
6. Display comparison charts

---

### 5.31 Test Files

#### `tests/conftest.py` -- Shared Fixtures
```python
@pytest.fixture
def config():                           # Loads config.yaml
def synthetic_data():                   # 200 synthetic samples
def preprocessed_data(config, ...):     # Full preprocessed pipeline output
def signature_db_path(config):          # Path to signatures.json
```

#### `tests/test_preprocessing.py`
Tests: synthetic data generation, pipeline output shapes, binary labels, scaling consistency, data types.

#### `tests/test_tier1.py`
Tests: DoS detection, benign passing, detection speed (<100ms), batch detection, NSL-KDD-specific Smurf attack detection.

#### `tests/test_tier2.py`
Tests: DNN/CNN/LSTM model building, prediction shapes, probability distributions summing to 1, binary model support, feature extractor reshaping.

#### `tests/test_tier3.py`
Tests: bit-depth reduction range, Gaussian smoothing shape, feature squeezing, ensemble with single/multiple models, full adversarial defense detection.

#### `tests/test_attacks.py`
Tests: FGSM/PGD perturbation bounds (must be <= epsilon), adversarial output in [0,1], evaluate_attack function, PyTorch DNN forward pass.

#### `tests/test_integration.py`
Tests: alert creation, priority scoring, alert summary, Tier 1 in pipeline.

#### `tests/test_performance.py`
Benchmarks:
- Tier 1 throughput: > 100 samples/sec
- DNN inference: < 100ms per sample
- FGSM attack: < 500ms for 10 samples

---

## 6. Execution Flow

### 6.1 Demo Mode (`python main.py --mode demo`)

```
1. main() parses CLI args
2. load_config() reads config/config.yaml
3. demo(config) is called

4. DataLoader.generate_synthetic(500)
   -> Creates DataFrame with 500 rows, NSL-KDD column structure
   -> 60% Normal, 20% DoS, 10% Probe, 6% R2L, 4% U2R

5. DataPreprocessor.run_pipeline(df, label_type='multiclass')
   -> clean_data(): Replace inf with NaN, fill NaN with median, drop duplicates
   -> encode_labels(): Create label_binary and label_multiclass columns
   -> encode_categorical(): One-hot encode protocol_type, service, flag
   -> split_data(): 70/15/15 split with stratification
   -> scale_features(): StandardScaler fitted on train
   -> select_features(): Top 35 features by mutual information
   -> handle_imbalance(): SMOTE on training set
   -> save_artifacts(): Save scaler, encoder, selector as .pkl

6. Tier1SignatureDetector(sig_path)
   -> Loads signatures.json (30+ rules)
   -> Tests with crafted attack sample: syn_flag_count=200 -> SYN Flood detected
   -> Tests with benign sample: syn_flag_count=1 -> No match

7. build_dnn(n_features, n_classes)
   -> Creates Keras DNN (256->128->64->32->5 with BN and Dropout)
   -> Trains for 5 epochs on training data
   -> Reports validation accuracy

8. FGSM Attack Test
   -> Creates PyTorchDNN (mirror of Keras DNN, untrained)
   -> Generates adversarial examples with epsilon=0.1
   -> Reports average perturbation magnitude

9. Prints summary of all working components
```

### 6.2 Training Mode (`python main.py --mode train`)

```
1. Load dataset (NSL-KDD/CICIDS2017/combined/synthetic)
2. Full preprocessing pipeline

3. Tier 2 Training:
   For each of [DNN, CNN, LSTM]:
     -> Build model with appropriate architecture
     -> Reshape data (DNN: flat, CNN: add channel, LSTM: add timestep)
     -> Train with EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
     -> Evaluate on validation set
   Select best model by val_accuracy, save to models/tier2/best_model.h5

4. Tier 3 Adversarial Training:
   -> Create PyTorchDNN(n_features, n_classes)
   -> Create AdversarialTrainer(model, config)
   -> For each epoch:
       For each batch:
         -> Generate FGSM adversarial examples (model.eval())
         -> Generate PGD adversarial examples (model.eval())
         -> Mix: 40% clean + 30% FGSM + 30% PGD
         -> Train on mixed batch (model.train())
       Evaluate on clean validation data
       If best accuracy: save to models/tier3/robust_model.pth
```

### 6.3 Evaluation Mode (`python main.py --mode evaluate`)

```
1. Load and preprocess data
2. Tier 1 Evaluation:
   -> Count signatures per category
   -> Report test set attack/normal distribution

3. Load Tier 2 Keras model (best_model.h5)
4. Load Tier 3 PyTorch model (robust_model.pth)

5. Generate adversarial examples using Tier 3 model as surrogate:
   -> FGSM with epsilon from config
   -> PGD with epsilon, alpha, iterations from config

6. Evaluate Tier 2 on clean data (full test set)
   -> Accuracy, precision, recall, F1, FPR, FNR, AUC-ROC
   -> Per-class metrics (Normal, DoS, Probe, R2L, U2R)

7. Evaluate Tier 2 on adversarial data (subset)
   -> Clean accuracy vs robust accuracy
   -> Accuracy drop and robustness ratio

8. Gate Tier 3 samples: only evaluate where Tier 2 says "benign" (adversarial evasion check)
9. Evaluate Tier 3 on gated clean data (Tier-2-benign samples)
10. Evaluate Tier 3 on gated adversarial data (Tier-2-benign samples)

11. Build tier comparisons (Tier1+2 vs Tier1+2+3)
12. Save all results to evaluation_results/ as JSON files
```

### 6.4 Runtime Detection Flow

```
New traffic sample arrives
    |
    v
[Tier 1: Signature Matching]
    - Compare against 30+ rules
    - 80% condition threshold
    - Match? -> ALERT (P1 if CRITICAL, P2 if HIGH)
    - No match? -> Continue
    |
    v
[Tier 2: ML Classification]
    - Preprocess (scale, select features)
    - Feed to DNN/CNN/LSTM
    - Get probability distribution over 5 classes
    - Predicted as Attack? -> ALERT (Tier 2, HIGH/MEDIUM)
    - Predicted as Normal? -> Continue (might be adversarial evasion)
    |
    v
[Tier 3: Adversarial Evasion Check]
    - Only runs on samples Tier 2 classified as benign
    - Feature squeezing detection:
      * Compare predictions on original vs squeezed input
      * Large difference = adversarial evasion
    - Robust classification:
      * Adversarially-trained model re-evaluates the sample
      * Ensemble voting for robust classification
    - Evasion caught? -> ALERT (CRITICAL, Priority 1)
    - All tiers agree benign? -> BENIGN (confirmed safe)
    |
    v
[Alert Manager]
    - Create structured alert with UUID, timestamp, priority
    - Log to alerts.log as JSON
    - Feed to dashboard
```

---

## 7. Key Concepts & Theory

### 7.1 Intrusion Detection Systems (IDS)

**What is an IDS?**
A system that monitors network traffic for malicious activity or policy violations.

**Types:**
- **Network IDS (NIDS):** Monitors network packets (this project)
- **Host IDS (HIDS):** Monitors system calls on a single machine
- **Signature-based:** Matches against known attack patterns (Tier 1)
- **Anomaly-based:** Learns normal behavior and flags deviations (Tier 2)

### 7.2 Network Attack Categories

| Category | What It Is | Real-World Example |
|----------|-----------|-------------------|
| **DoS (Denial of Service)** | Overwhelm a server so it can't serve legitimate users | SYN flood: send millions of half-open TCP connections |
| **Probe** | Scan a network to find vulnerabilities | Port scan: check which ports are open on a server |
| **R2L (Remote to Local)** | Gain unauthorized access from a remote machine | SSH brute force: try thousands of password combinations |
| **U2R (User to Root)** | Escalate privileges from normal user to root/admin | Buffer overflow: exploit a bug to gain root shell |

### 7.3 The NSL-KDD Dataset

- Derived from the original KDD Cup 1999 dataset
- **41 features** per network connection:
  - Basic: duration, protocol, service, flag
  - Content: bytes sent/received, login info, file operations
  - Traffic: connection counts, error rates, service distributions
- **125,973** training records, **22,544** test records
- Improved over KDD'99 by removing redundant records

### 7.4 The CICIDS2017 Dataset

- Created by the Canadian Institute for Cybersecurity in 2017
- **80+ features** per network flow:
  - Packet lengths, inter-arrival times, flag counts
  - Flow bytes/packets per second, idle times
- **~2.8 million** records across 5 days of captured traffic
- More representative of modern network attacks

### 7.5 Deep Learning Fundamentals

#### Neural Network Basics
```
Input Layer       Hidden Layers        Output Layer
[x1]  ----\      /--- [h1] ---\      /--- [y1]
[x2]  -----> W1 ---> [h2] --> W2 --> ---> [y2]
[x3]  ----/      \--- [h3] ---/      \--- [y3]
```

Each connection has a **weight**. Each neuron applies:
```
output = activation(sum(weight_i * input_i) + bias)
```

#### Activation Functions Used
- **ReLU:** `max(0, x)` -- fast, avoids vanishing gradients
- **LeakyReLU(0.2):** `max(0.2x, x)` -- allows small negative values (used in GAN)
- **Softmax:** converts logits to probabilities: `softmax(x_i) = exp(x_i) / sum(exp(x_j))`
- **Tanh:** maps to [-1, 1] (used in GAN generator output)
- **Sigmoid:** maps to [0, 1] (used for binary classification)

#### Batch Normalization
Normalizes each layer's input to have mean=0, std=1. Benefits:
- Faster convergence
- Reduces internal covariate shift
- Acts as a regularizer

#### Dropout
Randomly sets neurons to 0 during training with probability p. Benefits:
- Prevents co-adaptation of neurons
- Acts like training an ensemble of sub-networks

### 7.6 Adversarial Machine Learning

**What are adversarial examples?**
Inputs with intentionally small, carefully crafted perturbations that cause a model to misclassify.

**Visual analogy:**
```
Original:  [0.5, 0.3, 0.8, 0.1]  -> Model says: "Attack" (correct)
                 + [+0.1, -0.05, +0.03, -0.08]   (tiny perturbation)
Adversarial: [0.6, 0.25, 0.83, 0.02] -> Model says: "Normal" (WRONG!)
```

The perturbation is so small a human wouldn't notice the difference, but the model is fooled.

**Why do adversarial examples exist?**
Deep neural networks operate in very high-dimensional spaces. Their decision boundaries are complex and can be surprisingly close to training data points. Small perturbations can push inputs across these boundaries.

#### Attack Taxonomy

```
                  Adversarial Attacks
                  /                \
        White-box                 Black-box
   (know the model)          (don't know model)
        /       \
   One-step    Iterative
   (FGSM)     (PGD, C&W, DeepFool)

   Perturbation Norms:
   - L-inf: max change to any single feature (FGSM, PGD)
   - L2: total Euclidean distance (C&W)
   - L0: number of features changed (DeepFool, approximately)
```

#### Defense Taxonomy

```
                  Adversarial Defenses
                  /        |         \
         Adversarial    Input      Ensemble
         Training    Transformation  Voting
         (this project uses ALL THREE)
```

### 7.7 SMOTE (Synthetic Minority Over-sampling Technique)

**Problem:** In network traffic, 95%+ is benign. A model that always says "Normal" gets 95% accuracy but misses ALL attacks.

**How SMOTE works:**
1. Take a minority class sample (e.g., U2R attack)
2. Find its k nearest neighbors (also U2R attacks)
3. Create a NEW synthetic sample on the line between the original and a random neighbor

```
Original U2R sample A: [0.3, 0.7, 0.1]
Neighbor U2R sample B: [0.5, 0.6, 0.3]
Random ratio lambda = 0.4
New synthetic sample:  A + lambda * (B - A)
                     = [0.3, 0.7, 0.1] + 0.4 * [0.2, -0.1, 0.2]
                     = [0.38, 0.66, 0.18]
```

This creates realistic new minority samples, balancing the dataset.

### 7.8 Feature Selection with Mutual Information

**Mutual Information** measures how much knowing feature X reduces uncertainty about label Y.

```
MI(X, Y) = 0      -> X tells us nothing about Y
MI(X, Y) = high   -> X is very informative for predicting Y
```

`SelectKBest(mutual_info_classif, k=35)` ranks all features by MI and keeps the top 35. This:
- Reduces dimensionality (faster training)
- Removes noise features
- Captures non-linear dependencies (unlike correlation)

### 7.9 Wasserstein GAN with Gradient Penalty (WGAN-GP)

**Standard GAN problem:** Training is unstable. The generator and discriminator can oscillate without converging, or the generator can "mode collapse" (only produce one type of output).

**WGAN solution:** Use the Wasserstein distance (Earth Mover's distance) instead of KL/JS divergence. This provides meaningful gradients even when distributions don't overlap.

**Gradient Penalty:** Instead of clipping discriminator weights (WGAN original), add a penalty term that enforces the gradient norm to be close to 1:

```
D_loss = D(fake) - D(real) + lambda * GP

where GP = E[(||grad(D(interpolated))||_2 - 1)^2]
and interpolated = alpha * real + (1 - alpha) * fake
```

This is more stable than weight clipping and produces higher quality samples.

---

## 8. Error Handling & Edge Cases

### 8.1 Error Handling Patterns in the Code

| Location | Pattern | What It Does |
|----------|---------|-------------|
| `data_loader.py` line 108-113 | FileNotFoundError | Clear message when dataset files are missing |
| `main.py` line 144-148 | Fallback | If dataset not found, uses synthetic data instead of crashing |
| `ids_pipeline.py` lines 36-103 | Graceful degradation | Each tier init wrapped in try/except; system works with any subset of tiers |
| `preprocessor.py` line 116-119 | SMOTE guard | If < 2 samples in a class, skips SMOTE instead of crashing |
| `preprocessor.py` line 132-133 | Stratification guard | Disables stratified splitting if class counts are too low |
| `cw_attack.py` line 53-55 | ImportError fallback | If ART not installed, returns original inputs |
| `evaluator.py` line 130-153 | Adaptive subsampling | Caps adversarial evaluation at 5000 samples for speed |
| `components.py` line 828-844 | Feature selector fallback | If selector transform fails, falls back to first 35 features |

### 8.2 Potential Bugs and Weaknesses

#### 1. Scaler-Feature Mismatch in Dashboard
**File:** `components.py` line 831-834
```python
n = scaler.n_features_in_
if X.shape[1] >= n:
    X = scaler.transform(X[:, :n])
```
**Issue:** If the uploaded CSV has FEWER features than the scaler expects, scaling is silently skipped. This could lead to incorrect predictions.

**Fix:** Pad missing features with zeros and log a warning.

#### 2. Non-Transferable Adversarial Examples
**File:** `evaluator.py` line 204
```python
surrogate = tier3_torch   # Uses Tier 3 model to generate attacks against Tier 2
```
**Issue:** Adversarial examples generated against the Tier 3 PyTorch model may not be optimal attacks against the Tier 2 Keras model. This makes Tier 2's robustness evaluation somewhat optimistic.

**Fix:** Also generate adversarial examples using a surrogate of the Tier 2 architecture.

#### 3. Thread Safety in AlertManager
**Issue:** The `alerts` list is not thread-safe. In a production multi-threaded server, concurrent `create_alert()` calls could corrupt the list.

**Fix:** Use `threading.Lock` or a thread-safe queue.

#### 4. Feature Name Mismatch Between Datasets
**Issue:** CICIDS2017 uses names like `Flow Packets/s` while NSL-KDD uses `count`. When combining datasets, only numeric columns are kept, losing semantic meaning.

#### 5. GAN Module Disabled
**Issue:** The entire GAN module is commented out, meaning synthetic attack generation for data augmentation is not available.

#### 6. Hardcoded `[0, 1]` Clamp in Attacks
**File:** `fgsm.py` line 36
```python
x_adv = torch.clamp(x_adv, 0, 1)
```
**Issue:** Network features after StandardScaler can have values outside [0, 1]. This clamp may incorrectly restrict the adversarial search space.

**Fix:** Use the actual min/max of the training data as clamp bounds.

### 8.3 Edge Cases Handled Well

- **Empty signature conditions:** Returns `match_ratio = 0`, no crash
- **Single-sample input:** Feature extractor handles 1D arrays by adding batch dimension
- **Binary vs multiclass:** All models auto-detect and adjust output layer
- **Missing columns in combined dataset:** Filled with 0.0
- **No trained models:** Pipeline gracefully reports "model not found" and disables tier

---

## 9. How to Run the Project

### Prerequisites
- Python 3.9 or higher
- 16 GB RAM recommended (8 GB minimum for demo)
- pip package manager
- GPU optional (CPU works, just slower training)

### Installation

```bash
# 1. Clone the repository
git clone <repository-url>
cd adversarial-robust-ids

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 4. Install PyTorch (CPU version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 5. Install all other dependencies
pip install -r requirements.txt
```

### Running the System

```bash
# Quick demo (no dataset required)
python main.py --mode demo

# Train all models (uses synthetic data if no dataset found)
python main.py --mode train

# Train with a specific dataset
python main.py --mode train --dataset CICIDS2017

# Run evaluation
python main.py --mode evaluate

# Launch the dashboard
python main.py --mode dashboard
# Opens at http://localhost:8501

# Run tests
pytest tests/ -v
```

### Dataset Setup (Optional, for real data)

**NSL-KDD:**
1. Download from https://www.unb.ca/cic/datasets/nsl.html
2. Place `KDDTrain+.txt` and `KDDTest+.txt` in `data/raw/NSL-KDD/`
3. Set `dataset.primary: "NSL-KDD"` in `config/config.yaml`

**CICIDS2017:**
1. Download from https://www.unb.ca/cic/datasets/ids-2017.html
2. Place CSV files in `data/raw/CICIDS2017/`
3. Set `dataset.primary: "CICIDS2017"` in `config/config.yaml`

### Expected Output (Demo Mode)

```
2024-01-15 14:30:00 | IDS-Demo | INFO | Starting demo with synthetic data...
2024-01-15 14:30:00 | IDS-Demo | INFO | Generated synthetic data: (500, 42)
2024-01-15 14:30:02 | IDS-Demo | INFO | Preprocessed: 245 train, 53 val, 52 test
2024-01-15 14:30:02 | IDS-Demo | INFO | Features: 35, Classes: 5
2024-01-15 14:30:02 | IDS-Demo | INFO | Tier 1 test: is_attack=True, type=SYN Flood, time=0.05ms
2024-01-15 14:30:02 | IDS-Demo | INFO | Tier 1 benign test: is_attack=False
2024-01-15 14:30:02 | IDS-Demo | INFO | Training quick DNN model (5 epochs)...
Epoch 1/5 ... accuracy: 0.72
Epoch 5/5 ... accuracy: 0.88
2024-01-15 14:30:10 | IDS-Demo | INFO | DNN Val Accuracy: 0.8800
2024-01-15 14:30:10 | IDS-Demo | INFO | Testing FGSM attack...
2024-01-15 14:30:10 | IDS-Demo | INFO | FGSM avg perturbation: 0.0523

============================================================
DEMO COMPLETE - All components working!
============================================================
```

### Expected Evaluation Results

From the actual `evaluation_results.json`:

| Metric | Tier 2 (DNN) | Tier 3 (Robust DNN) |
|--------|-------------|---------------------|
| Clean Accuracy | 99.25% | 96.46% |
| Clean Precision | 99.43% | 98.04% |
| Clean Recall | 99.25% | 96.46% |
| Clean F1 | 99.31% | 97.03% |
| FPR | 0.18% | 1.00% |
| AUC-ROC | 0.9998 | 0.9970 |
| FGSM Robust Accuracy | 36.42% | **87.76%** |
| PGD Robust Accuracy | 36.44% | **80.02%** |
| FGSM Accuracy Drop | 62.84pp | **9.66pp** |
| PGD Accuracy Drop | 62.82pp | **17.40pp** |

**Key takeaway:** Tier 2 has slightly higher clean accuracy (99.25% vs 96.46%) but collapses under adversarial attack (drops to ~36%). Tier 3 sacrifices ~3% clean accuracy but maintains 80-88% accuracy under attack. This is the core value proposition of the project.

---

## 10. Improvements & Scalability

### 10.1 What Can Be Improved

#### Architecture Improvements
1. **Transformer-based model:** Replace LSTM with a Transformer encoder for better pattern recognition in network flows.
2. **AutoML for hyperparameters:** Use Optuna or Ray Tune to optimize learning rate, dropout, layer sizes.
3. **Multi-task learning:** Train one model to simultaneously detect attack type and adversarial perturbation.

#### Adversarial Improvements
4. **Certified defenses:** Use randomized smoothing to provide mathematical guarantees on robustness (not just empirical).
5. **Adaptive attacks:** Test with AutoAttack (combines multiple attacks adaptively) for a more realistic evaluation.
6. **Fix the [0,1] clamp issue:** Use actual data bounds for adversarial perturbation clamping.

#### Data Improvements
7. **Re-enable the GAN module:** Fix training stability and use for data augmentation.
8. **Add CICIDS2018 support:** More recent dataset with additional attack types.
9. **Online learning:** Update models incrementally as new traffic arrives.

#### Production Improvements
10. **Real-time packet capture:** Integrate with tools like Scapy or dpkt to process live network traffic.
11. **Model serving:** Deploy models with TensorFlow Serving or TorchServe for production inference.
12. **API endpoints:** Add REST API for detection (currently CLI-only).

### 10.2 How to Scale the System

```
Current Architecture:
  Single machine, synchronous processing

Scaled Architecture:
  +------------------+     +-----------------+
  | Network Tap /    |---->| Message Queue   |
  | Packet Capture   |     | (Kafka/RabbitMQ)|
  +------------------+     +--------+--------+
                                    |
                    +---------------+--------------+
                    |               |               |
              +-----v-----+  +-----v-----+  +-----v-----+
              | Tier 1     |  | Tier 1     |  | Tier 1     |
              | Worker 1   |  | Worker 2   |  | Worker N   |
              +-----+------+  +-----+------+  +-----+------+
                    |               |               |
                    +-------+-------+-------+-------+
                            |
                    +-------v-------+
                    | Tier 2 GPU    |
                    | Batch Inference|
                    +-------+-------+
                            |
                    +-------v-------+
                    | Tier 3 GPU    |
                    | (only attacks)|
                    +-------+-------+
                            |
                    +-------v-------+
                    | Alert DB      |
                    | (PostgreSQL)  |
                    +-------+-------+
                            |
                    +-------v-------+
                    | Dashboard     |
                    | (WebSocket)   |
                    +---------------+
```

**Key scaling decisions:**
- Tier 1 can be parallelized easily (stateless pattern matching)
- Tier 2 benefits from GPU batch inference
- Tier 3 only processes Tier 2-flagged samples (natural load reduction)
- Use a message queue to decouple ingestion from processing

### 10.3 Performance Optimizations

1. **Batch inference:** Process multiple samples at once (already supported via `detect_batch`)
2. **Model quantization:** Convert float32 models to int8 for 2-4x faster inference
3. **ONNX export:** Convert Keras and PyTorch models to ONNX for optimized runtime
4. **Feature caching:** Cache feature selection masks to avoid recomputation
5. **Signature indexing:** Build an inverted index on signature conditions for O(1) lookup instead of linear scan

---

## 11. Interview Questions

### Basic Questions

**Q1: What is an Intrusion Detection System?**
**A:** An IDS monitors network traffic for suspicious activity. It can be signature-based (matching known patterns) or anomaly-based (detecting deviations from normal behavior). This project implements both approaches in a three-tier architecture.

**Q2: What are the five attack categories used in this project?**
**A:** Normal (benign traffic), DoS (Denial of Service -- overwhelming resources), Probe (scanning/reconnaissance), R2L (Remote to Local -- unauthorized remote access), U2R (User to Root -- privilege escalation).

**Q3: Why is class imbalance a problem in IDS?**
**A:** Network traffic is naturally ~95% benign. A model that always predicts "Normal" achieves 95% accuracy but catches zero attacks. We use SMOTE to generate synthetic minority class samples, ensuring the model learns to detect rare attack types.

**Q4: What is the difference between precision and recall in IDS context?**
**A:** Precision = "Of all alerts raised, what % are real attacks?" (low precision = too many false alarms). Recall = "Of all real attacks, what % did we detect?" (low recall = missed attacks). In IDS, recall is often more important -- missing an attack is worse than a false alarm.

**Q5: What does StandardScaler do?**
**A:** Transforms each feature to have mean=0 and standard deviation=1. Formula: `z = (x - mean) / std`. This is crucial because neural networks work best when all features are on the same scale. Without it, features with large values (like byte counts) would dominate features with small values (like flag counts).

### Intermediate Questions

**Q6: What is an adversarial example and why does it matter for IDS?**
**A:** An adversarial example is a malicious input with tiny, carefully crafted perturbations that cause a neural network to misclassify it. In IDS context, an attacker could take known malicious traffic and add small noise to evade ML-based detection, while the traffic still achieves its malicious purpose. This project addresses this by training models specifically to resist such perturbations.

**Q7: Explain the FGSM attack algorithm.**
**A:** FGSM (Fast Gradient Sign Method) works by:
1. Computing the gradient of the loss function with respect to the input
2. Taking only the SIGN of each gradient element (not the magnitude)
3. Multiplying by epsilon (perturbation size)
4. Adding this to the original input

Formula: `x_adv = x + epsilon * sign(grad_x(loss(model(x), y)))`

It exploits the linearity of neural networks -- the dot product of the weight vector and the signed gradient always increases the loss, regardless of input dimensionality.

**Q8: Why does this project use both TensorFlow AND PyTorch?**
**A:** Strategic framework selection. TensorFlow/Keras is used for Tier 2 models because it excels at standard training with callbacks (EarlyStopping, ModelCheckpoint). PyTorch is used for adversarial attacks and Tier 3 because it provides fine-grained gradient control via `requires_grad_()` and `.backward()`, which is essential for computing input gradients (not weight gradients). The `PyTorchDNN` class mirrors the Keras architecture to maintain consistency.

**Q9: How does adversarial training work in this project?**
**A:** Each training batch is split: 40% clean samples + 30% FGSM adversarial samples + 30% PGD adversarial samples. The adversarial examples are generated ON-THE-FLY against the current model state. The model learns to classify correctly regardless of whether the input is clean or perturbed. This smooths the decision boundary and makes the model robust, at the cost of a small clean accuracy decrease (~3% in our results).

**Q10: What is the role of feature squeezing in adversarial detection?**
**A:** Feature squeezing reduces input precision (e.g., from 32-bit to 4-bit depth). For clean inputs, predictions barely change. For adversarial inputs, the carefully crafted perturbation is destroyed by the precision reduction, causing a significantly different prediction. By comparing predictions before and after squeezing, we can DETECT adversarial inputs (L1 distance > threshold).

**Q11: Explain the difference between PGD and FGSM.**
**A:** FGSM takes a single large step in the gradient direction. PGD takes many small steps (alpha-sized) iteratively, re-computing the gradient each time, and projecting back into the epsilon-ball after each step. PGD is strictly stronger -- it's the optimal attack within the L-infinity threat model when given enough iterations. FGSM is faster (1 forward + backward pass) but weaker.

**Q12: Why does Tier 3 only evaluate on samples Tier 2 classified as benign?**
**A:** This matches the real pipeline behavior. In production, if Tier 2 detects an attack, the alert is raised immediately -- no need for further checking. Tier 3 only runs on samples Tier 2 classified as benign, because those are the ones that might be adversarial evasion attacks -- malicious traffic crafted to fool Tier 2. The adversarially-trained Tier 3 model is specifically designed to catch what standard ML models miss.

### Advanced/System Design Questions

**Q13: Design a production IDS that handles 10Gbps network traffic.**
**A:**
1. **Packet capture:** Use DPDK or netmap for kernel-bypass packet capture
2. **Flow aggregation:** Group packets into flows (5-tuple: src IP, dst IP, src port, dst port, protocol) using a hash table with timeout-based flow expiration
3. **Feature extraction:** Extract flow-level features in a streaming fashion
4. **Tier 1 at line rate:** Implement signature matching in FPGA or using Intel Hyperscan regex engine for 10Gbps throughput
5. **Tier 2 batch GPU:** Accumulate flows for 100ms, batch them, run DNN inference on GPU
6. **Tier 3 selective:** Only 1-5% of traffic triggers Tier 3, making it feasible on GPU
7. **Distributed architecture:** Multiple capture points feed into Kafka; separate consumer groups for each tier; results aggregated in a time-series database (InfluxDB)

**Q14: How would you evaluate whether this IDS is ready for production deployment?**
**A:**
1. **Adversarial robustness:** Test with AutoAttack and adaptive attacks (not just FGSM/PGD)
2. **False positive rate:** In production, even 1% FPR on millions of flows = thousands of false alerts/day. Target FPR < 0.01%
3. **Latency:** Measure end-to-end detection latency (must be < 100ms for near-real-time)
4. **Throughput:** Load test at expected traffic volume
5. **Concept drift:** Test on traffic from different time periods (attack patterns evolve)
6. **Evasion testing:** Red team exercise where security experts try to bypass the system
7. **Operational testing:** Shadow mode alongside existing IDS for 30 days, compare detection rates

**Q15: What are the limitations of training on NSL-KDD/CICIDS2017?**
**A:**
1. **Dataset age:** NSL-KDD is from 1999, CICIDS2017 is from 2017. Modern attacks (ransomware C2, zero-day exploits, encrypted channel abuse) are not represented
2. **Simulated attacks:** Both datasets contain attacks generated in controlled lab environments, which may differ from real-world attack traffic
3. **Feature engineering:** The extracted features may not capture all relevant attack characteristics (e.g., payload content is not included)
4. **Class distribution:** Even with SMOTE, the model's U2R detection may be unreliable due to very few real U2R samples
5. **Encrypted traffic:** Modern traffic is largely encrypted (HTTPS/TLS). These datasets contain mostly plaintext traffic features

**Q16: Explain the trade-off between clean accuracy and adversarial robustness.**
**A:** This is a fundamental trade-off in adversarial ML. Our results show it clearly: Tier 2 achieves 99.25% clean accuracy but drops to 36% under PGD. Tier 3 achieves 96.46% clean accuracy but only drops to 80% under PGD. The adversarially trained model has a smoother, wider-margin decision boundary which is harder to cross with small perturbations, but this smoother boundary is slightly less precise on clean data. The ~3% clean accuracy cost buys a ~44pp improvement in robust accuracy. In a security context, this trade-off is almost always worth it.

**Q17: How does the Wasserstein distance differ from KL/JS divergence in GAN training?**
**A:** KL/JS divergence become infinite or undefined when the real and generated distributions don't overlap (which is common early in training). This causes the discriminator to become perfect, providing zero gradient to the generator ("vanishing gradient" problem). The Wasserstein distance (Earth Mover's Distance) measures how much "mass" must be moved to transform one distribution into another. It always provides a meaningful gradient, even when distributions are disjoint, making training much more stable.

**Q18: Why is mutual information preferred over correlation for feature selection in this project?**
**A:** Correlation (Pearson's r) only captures LINEAR relationships. Many network attack patterns involve non-linear feature interactions. For example, a SYN flood has HIGH syn_count AND LOW ack_count -- neither feature alone has a strong linear correlation with the attack label, but together they're highly informative. Mutual information captures ALL statistical dependencies (linear and non-linear) between a feature and the target, making it superior for this use case.

---

## 12. Summary Cheat Sheet

### Architecture at a Glance
```
Tier 1: Signature-Based  ->  30+ rules, JSON database, 80% threshold matching
Tier 2: ML-Based         ->  DNN/CNN/LSTM (Keras), best-model selection, 99%+ clean accuracy
Tier 3: Adversarial-Robust -> Adversarial training (FGSM+PGD), feature squeezing, ensemble voting
```

### Key Numbers to Remember
| Metric | Value |
|--------|-------|
| Attack categories | 5 (Normal, DoS, Probe, R2L, U2R) |
| Signature rules | 30+ |
| Selected features | 35 (from 41+ via mutual information) |
| Training split | 70% / 15% / 15% |
| Adversarial training mix | 40% clean / 30% FGSM / 30% PGD |
| Tier 2 clean accuracy | 99.25% |
| Tier 3 clean accuracy | 96.46% |
| Tier 2 under PGD | 36.44% (collapses) |
| Tier 3 under PGD | 80.02% (robust) |
| Feature squeezing bit depth | 4 (16 discrete levels) |

### Key Files to Know
```
main.py                           -> Entry point, 5 modes
config/config.yaml                -> All configuration
src/preprocessing/preprocessor.py -> 11-step preprocessing pipeline
src/tier2_ml_detection/models.py  -> DNN/CNN/LSTM definitions
src/adversarial_attacks/fgsm.py   -> Core FGSM implementation (30 lines)
src/tier3_adversarial_defense/adversarial_training.py -> THE key innovation
src/evaluation/evaluator.py       -> Complex evaluation with gating
src/integration/ids_pipeline.py   -> Three-tier orchestrator
src/dashboard/components.py       -> All dashboard UI
```

### Design Patterns Used
| Pattern | Where | Why |
|---------|-------|-----|
| **Strategy** | `FeatureExtractor` | Different reshaping for DNN/CNN/LSTM |
| **Pipeline** | `DataPreprocessor.run_pipeline()` | Chained data transformations |
| **Facade** | `AdversarialRobustIDS` | Simplifies three-tier system behind single `detect()` |
| **Factory** | `Tier2Trainer.train_model()` | Creates different model types based on string |
| **Observer** | Keras callbacks | EarlyStopping, ModelCheckpoint react to training events |
| **Wrapper/Adapter** | `ModelWrapper` | Unified interface for Keras and PyTorch models |
| **Template Method** | `SystemEvaluator` | Common evaluation structure with tier-specific implementations |

### Quick Formulas
```
FGSM:       x_adv = x + epsilon * sign(grad_x(loss))
PGD:        repeat: x_adv += alpha * sign(grad); project to epsilon-ball
SMOTE:      x_new = x_i + lambda * (x_neighbor - x_i), lambda in [0,1]
Std Scale:  z = (x - mean) / std
Mutual Info: MI(X,Y) = sum P(x,y) * log(P(x,y) / (P(x)*P(y)))
F1-Score:   2 * (precision * recall) / (precision + recall)
FPR:        FP / (FP + TN)
Robustness: robust_accuracy / clean_accuracy
```

### Common Commands
```bash
python main.py --mode demo                         # Quick test
python main.py --mode train                        # Train all models
python main.py --mode train --dataset CICIDS2017   # Train on specific dataset
python main.py --mode evaluate                     # Run evaluation
python main.py --mode dashboard                    # Launch web dashboard
pytest tests/ -v                                   # Run all tests
pytest tests/test_tier1.py -v                      # Run specific test file
```
