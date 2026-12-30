# Breast Cancer Diagnosis Classification with Classical Machine Learning

> **Final Project — Introduction to Bioinformatics**  
> **Master's Degree in Bioinformatics for Health Sciences** | **Universidade da Coruña (UDC)**  
> **Repository:** `IB_FinalPresentation`

---

## Authors

| Name |  Contact |
| --- | --- |
| `Paula Hong Castro Doce` | `https://github.com/paulahong` |
| `Elena Kai Quelle Lombardía` | `https://github.com/Kaiquelle` |
| `Raquel Suárez Sánchez` | `https://github.com/RaquelSuarezSanchez` |

*(Academic Year: `[2026–2027]` · Instructor: `Cristian R. Munteanu`)*

---

## Project Overview

This project builds an interpretable, leak-free **classical Machine Learning pipeline** to perform binary classification of breast tumors (**Benign vs. Malignant**) using the **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset (`data.csv`).

Rather than relying on complex Deep Learning models, the analysis focuses on lightweight, transparent classifiers—**Logistic Regression**, **Support Vector Machine (RBF kernel)**, and **Random Forest**—that are well suited for small tabular clinical datasets and allow meaningful inspection of which tumor measurements drive predictions.

Because this is a medical screening problem, model evaluation prioritizes **Recall** (minimizing missed malignant cases / false negatives), **F1-score**, and **ROC-AUC** alongside standard **Accuracy** and **Precision**.

---

## Dataset

* **File:** `data.csv` — Wisconsin Diagnostic Breast Cancer (WDBC) (`https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data/data`)
* **Cleaned dimensions:** `569` samples × `30` numeric predictor features
* **Cleaning steps:**
  * Removed `Unnamed: 32` (`569` missing values from CSV formatting)
  * Removed `id` (record identifier with no predictive value)
  * Encoded `diagnosis` as binary `target`: `B` (Benign) → `0`, `M` (Malignant) → `1`
* **Class distribution:**
  * **Benign (`0`):** `357` samples (`62.74%`)
  * **Malignant (`1`):** `212` samples (`37.26%`)
* **Collinearity:** Exploratory correlation analysis identified **`21` feature pairs with `|r| > 0.90`** (primarily among size-related features such as `radius`, `perimeter`, and `area`). This is accounted for when interpreting feature importance.

---

## Repository Structure

```text
IB_FinalPresentation/
├── data.csv                           # WDBC dataset
├── main.ipynb                         # Complete analysis, modeling, evaluation & interpretability notebook
├── exploracion_datos.ipynb            # Data cleanup and exploration
├── requirements.txt                   # Python dependencies
└── README.md                          # Project documentation
```

---

## Workflow Overview (`main.ipynb`)

1. **Import Libraries & Load Data:** Configure visualization defaults and inspect the raw CSV table.
2. **Basic Data Cleaning & Variable Setup:** Check for missing values and exact duplicates, drop residual columns (`Unnamed: 32`, `id`), encode `target`, verify data integrity with assertions, and separate `X` and `y`.
3. **Basic Feature Exploration:** Inspect data types, class balance plot, and descriptive statistics highlighting scale differences across features.
4. **Correlation & Multicollinearity Analysis:** Visualize `_mean` feature correlations via heatmap and list all strongly correlated pairs (`|r| > 0.90`) across the 30 features (purely exploratory).
5. **Stratified Train-Test Split:** Split data **80% train (`455` samples) / 20% test (`114` samples)** using `stratify=y` and `random_state=42` *before* any scaling or feature selection.
6. **Model Setup & Cross-Validation Strategy:** Define 5-fold stratified CV exclusively on `X_train`, configure the three classifiers plus a **Dummy Baseline** (`most_frequent`), and specify evaluation metrics.
7. **Cross-Validation Comparison (All 30 Features):** Evaluate every model inside a `Pipeline([StandardScaler, model])` to guarantee zero data leakage, reporting average metrics, fold-to-fold standard deviation, and grouped bar plots.
8. **Overfitting Check:** Compare training vs. validation scores across folds to detect memorization vs. generalization.
9. **Feature Selection Comparison (`SelectKBest`):** Evaluate univariate ANOVA F-score filtering (`k ∈ {10, 15, 20, 25}`) inside CV pipelines against the full 30-feature baseline, including line plots of `F1` and `Recall` vs. `k`.
10. **Final Model Training & Test Evaluation:** Fit the final `Logistic Regression` pipeline (`k = 20`) on `X_train` and evaluate once on the unseen test set (`X_test`), reporting core metrics, classification report, and confusion matrix.
11. **Model Interpretability & Feature Importance:** Analyze standardized `Logistic Regression` coefficients alongside **Permutation Importance** (`scoring="f1"`, 20 repeats on `X_test`).
12. **Overall Conclusions** 

---

## Results

### 1. Baseline & 5-Fold Cross-Validation (All 30 Features, `X_train`)

| Model | Accuracy | Precision | Recall (± std) | F1-score (± std) | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **0.9736** | **0.9771** | **0.9529 (± 0.0399)** | **0.9640 (± 0.0207)** | **0.9958** |
| **SVM (RBF)** | 0.9714 | 0.9769 | 0.9471 (± 0.0343) | 0.9610 (± 0.0082) | 0.9949 |
| **Random Forest** | 0.9626 | 0.9638 | 0.9353 (± 0.0390) | 0.9489 (± 0.0210) | 0.9889 |
| *Dummy Baseline (always Benign)* | *0.6264* | *0.0000* | *0.0000* | *0.0000* | *0.5000* |

* All three classifiers vastly outperform the naive baseline.
* `Logistic Regression` leads across every average metric, while `SVM (RBF)` is a very close runner-up (`ΔF1 = -0.0030`) with the lowest F1 variance across folds.

### 2. Overfitting Check (5-Fold CV, F1-score)

| Model | Train F1 | Validation F1 | Gap (`Train - Val`) |
| --- | ---: | ---: | ---: |
| **Logistic Regression** | 0.9836 | 0.9640 | **0.0196** |
| **SVM (RBF)** | 0.9813 | 0.9610 | 0.0203 |
| **Random Forest** | 1.0000 | 0.9489 | 0.0511 |

* `Logistic Regression` and `SVM (RBF)` generalize smoothly (`Gap_F1 ≈ 0.02`).
* Default `Random Forest` memorizes the training folds (`Train F1 = 1.0000`), reflecting unregularized tree depth.

### 3. Feature Selection (`SelectKBest` with `f_classif`, 5-Fold CV)

Univariate feature reduction never exceeded the 30-feature baseline, though `k = 25` preserved full Recall across all models:

| Features (`k`) | Logistic Regression F1 (Δ) | Logistic Regression Recall (Δ) | SVM (RBF) F1 (Δ) | Random Forest F1 (Δ) |
| :---: | ---: | ---: | ---: | ---: |
| **30 (all)** | 0.9640 (—) | 0.9529 (—) | 0.9610 (—) | 0.9489 (—) |
| **25** | 0.9640 (-0.0001) | 0.9529 (0.0000) | 0.9610 (0.0000) | 0.9461 (-0.0027) |
| **20** | 0.9572 (-0.0068) | 0.9353 (-0.0176) | 0.9553 (-0.0057) | 0.9463 (-0.0026) |
| **15** | 0.9213 (-0.0428) | 0.9000 (-0.0529) | 0.9208 (-0.0402) | 0.9313 (-0.0176) |
| **10** | 0.9370 (-0.0271) | 0.9176 (-0.0353) | 0.9289 (-0.0321) | 0.9288 (-0.0201) |

*(Aggressive filtering at `k = 10` and `k = 15` degrades performance noticeably because univariate ANOVA F-scores select redundant correlated features while discarding complementary signal.)*

### 4. Final Test Set Performance (`Logistic Regression`, `k = 20`, `n = 114`)

| Metric | Value |
| --- | ---: |
| **Accuracy** | **0.9825** |
| **Precision** | **1.0000** |
| **Recall** | **0.9524** |
| **F1-score** | **0.9756** |
| **ROC-AUC** | **0.9964** |

* **Confusion Matrix:** `TN = 72`, `FP = 0`, `FN = 2`, `TP = 40` (**112 / 114** correctly classified).
* **Per-class summary:** Benign (`n = 72`) achieved Recall `1.00` / Precision `0.97` / F1 `0.99`; Malignant (`n = 42`) achieved Precision `1.00` / Recall `0.95` / F1 `0.98`.
* *Methodological note:* Although `k = 20` achieves strong test metrics, `k = 25` and `k = 30` scored slightly higher in 5-fold CV for `Logistic Regression`. Given the small test set (`42` malignant cases), test results should be interpreted alongside the CV evidence.

---

## Model Interpretability

Both standardized `Logistic Regression` coefficients and test-set `Permutation Importance` share **8 of their Top 10 features**, led by extreme-value (`_worst`) tumor geometry and texture measurements:

* **Shared Top Predictors:** `concave points_worst`, `smoothness_worst`, `concave points_mean`, `texture_worst`, `symmetry_worst`, `radius_worst`, `area_worst`, and `compactness_mean`.
* **Collinearity Effects:** `compactness_mean` receives a negative standardized weight (`-0.8433`), a typical compensation effect among correlated features—so individual coefficients should not be read as isolated causal effects. Likewise, `radius_se` (`1.1540`) and `area_se` (`0.8402`) rank in the coefficient Top 10 but not in Permutation Importance, where `concavity_worst` and `perimeter_worst` appear instead.
* **Small-Sample Variance:** With `114` test samples and correlated predictors that partially mask one another when shuffled, Permutation Importance standard deviation exceeds the mean for `perimeter_worst` (`0.0100 ± 0.0139`), `area_worst` (`0.0086 ± 0.0105`), and `compactness_mean` (`0.0041 ± 0.0131`).

---

## Getting Started

1. **Clone the repository** (or download the project files):
   ```bash
   git clone https://github.com/RaquelSuarezSanchez/IB_FinalPresentation 
   cd IB_FinalPresentation
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook:**
   * Open `main.ipynb` in Jupyter Notebook, JupyterLab, VS Code, or Google Colab.
   * Make sure `data.csv` is in the same directory as `main.ipynb`.
   * Select **Kernel → Restart & Run All** to reproduce all tables, metrics, and plots in order.