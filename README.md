# Organic Farming Suitability Classification Using Machine Learning

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Pytest-6%2F6%20Passing-2ea44f?logo=pytest&logoColor=white)](#5-automated-testing--verification)
[![Reproducible](https://img.shields.io/badge/Reproducibility-RANDOM__STATE%3D42-6f42c1)](#4-how-to-run-step-by-step-guide)

An end-to-end, reproducible supervised binary classification project that predicts whether a given **crop–field combination** is **Suitable (`1`)** or **Not Suitable (`0`)** for transitioning to organic farming, using 1,000 instances of soil chemistry, macro/micronutrient, climate, and historical farming data aligned with India's **Soil Health Card (SHC)** framework.

> **Mandatory Scientific Disclosure**: As stated in [`organic_farming_dataset_README.txt`](organic_farming_dataset_README.txt), the dataset (`organic_farming_suitability_1000_source_calibrated.csv`) is **source-calibrated synthetic data** generated for educational machine learning workflows using realistic Indian SHC parameter ranges. It is **not** a collection of authentic field/laboratory records and does not constitute an official **NPOP** organic certification tool.

---

## 1. Problem Statement & Domain Context

Organic farming eliminates synthetic fertilizers and chemical pesticides, relying instead on natural soil microbial ecosystems, organic matter cycling, and biological pest control. Converting a conventional farm to organic farming is risky if the soil is depleted or carries heavy chemical residues.

- **Indian Standards (NPOP)**: Under India's **National Programme for Organic Production (NPOP)**, conventional farms typically require a **2–3 year conversion period** after stopping synthetic inputs before produce can be certified organic.
- **Soil Health Card (SHC) Alignment**: The dataset captures all 12 Indian SHC soil parameters (`pH`, `EC`, `Organic Carbon`, `N`, `P`, `K`, `S`, `Zn`, `Fe`, `Mn`, `Cu`, `B`) alongside climate (`Annual_Rainfall_mm`, `Mean_Temperature_C`, `Soil_Moisture_pct`) and farming history (`Previous_Fertilizer_Usage`, `Previous_Pesticide_Usage`, `Years_Chemical_Input`).
- **Objective**: Build a clean, leakage-free ML workflow comparing **Logistic Regression**, **K-Nearest Neighbors (KNN)**, **Decision Tree**, and **Random Forest** across all 6 required metrics (**Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC**) plus **Feature Importance / Explainability**.

---

## 2. Project File Structure

```text
Soil Fertility Classification Using Machine Learning/
├── organic_farming_suitability_1000_source_calibrated.csv  # 1,000-row x 24-col dataset (0 missing values)
├── organic_farming_dataset_README.txt                      # Original dataset provenance & synthetic disclosure
├── requirements.txt                                        # Pinned Python dependencies for reproducibility
├── .gitignore                                              # Excludes .venv/, caches, checkpoints (tracks outputs/)
├── README.md                                               # Complete documentation, results & viva guide (this file)
├── REPORT_DRAFT.md                                         # Structured college report draft ready for submission
│
├── src/
│   └── run_pipeline.py                                     # Deterministic 6-stage ML pipeline (RANDOM_STATE=42)
│
├── notebooks/
│   └── organic_farming_suitability_analysis.ipynb          # Executed storytelling notebook (code + markdown analysis)
│
├── tests/
│   └── test_pipeline.py                                    # Pytest suite verifying schema, anti-leakage & metrics
│
└── outputs/
    ├── results_summary.json                                # Machine-readable JSON summary of all metrics & params
    ├── tables/
    │   ├── eda_group_comparison.csv                        # Suitable vs Not Suitable mean, median & correlations
    │   ├── model_comparison.csv                            # Side-by-side 4-model benchmark table
    │   └── feature_importance.csv                          # Random Forest importance + Logistic Regression coefs
    └── figures/
        ├── 01_class_balance.png                            # Target class distribution (57.7% vs 42.3%)
        ├── 02_numerical_distributions.png                  # Histograms + KDE of key soil & history features
        ├── 03_correlation_heatmap.png                      # Numerical feature correlation matrix
        ├── 04_suitability_by_history.png                   # Suitability rate by fertilizer, pesticide & soil type
        ├── 05_confusion_matrices.png                       # 2x2 test-set confusion matrices for all 4 models
        ├── 06_roc_curves.png                               # Combined ROC curves with AUC legend
        ├── 07_feature_importance_rf.png                    # Top 10 Random Forest predictors
        └── 08_logistic_coefficients.png                    # Top positive & negative directional LR coefficients
```

---

## 3. Extra-Marks Engineering Highlights

These methodological choices go beyond a basic script and directly address common grading rubrics for **reproducibility, scientific rigor, and ML best practices**:

1. **Critical Target Leakage Detection & Prevention**:
   - Auditing the raw CSV revealed that `Suitability_Score` directly thresholds into `Organic_Farming_Suitability` at **`55.0`** (`Not Suitable`: `4.5–55.0`; `Suitable`: `55.0–89.3`).
   - Leaving `Suitability_Score` in `X` would leak the target and produce fake ~99.9% accuracy. Both `Sample_ID` (unique identifier) and `Suitability_Score` (target leakage) are **strictly dropped before modeling** and guarded by an automated `pytest` assertion.
2. **Zero Preprocessing Leakage (`Pipeline` + `ColumnTransformer`)**:
   - The stratified 80/20 split (`800` train / `200` test, `stratify=y`, `random_state=42`) is performed **strictly before** fitting any scaler or encoder.
   - `StandardScaler` (16 numerical features), `OrdinalEncoder` (`Previous_Pesticide_Usage`: `Low < Moderate < High`), and `OneHotEncoder(handle_unknown="ignore")` (`State`, `Soil_Type`, `Crop`, `Previous_Fertilizer_Usage`) are fitted exclusively on training folds inside `sklearn.pipeline.Pipeline`.
3. **Naive Baseline + 5-Fold Stratified Cross-Validation**:
   - Every classifier is benchmarked against a `DummyClassifier(strategy="most_frequent")` baseline (**57.5% accuracy**) and tuned via `GridSearchCV` using 5-fold `StratifiedKFold` optimizing `roc_auc`.
   - Reporting **Train Accuracy vs. 5-Fold CV ROC-AUC vs. Test Accuracy** explicitly diagnoses overfitting.
4. **Dual Explainability (Magnitude + Direction)**:
   - Combines **Random Forest Gini Importance** (which features matter most) with **Logistic Regression standardized log-odds coefficients** (whether each feature pushes suitability *up* or *down*).
5. **Automated Test Suite (`tests/test_pipeline.py`)**:
   - Verifies dataset integrity, forbidden leakage column exclusion, stratified split balance, NaN-free preprocessing, baseline beat, probability bounds `[0, 1]`, and output artifact creation.

---

## 4. How-To Run (Step-by-Step Guide)

### Step 1: Clone the Repository
```bash
git clone https://github.com/salikahmadkhan03-glitch/Soil-Fertility-Classification-Using-MchineLearning.git
cd Soil-Fertility-Classification-Using-MchineLearning
```

### Step 2: Create & Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Full Reproducible ML Pipeline
```bash
python src/run_pipeline.py
```
This regenerates all 8 high-DPI charts in `outputs/figures/`, all 3 tables in `outputs/tables/`, and `outputs/results_summary.json`.

### Step 5: Open the Storytelling Jupyter Notebook
```bash
jupyter notebook notebooks/organic_farming_suitability_analysis.ipynb
```

---

## 5. Automated Testing & Verification

Run the `pytest` suite to verify that data cleaning, anti-leakage protections, model training, and artifact exports all work cleanly:

```bash
pytest -v
```

**Verified Test Results (`6/6 PASSED`):**
- `test_dataset_schema_and_cleanliness` — PASSED
- `test_target_leakage_columns_excluded` — PASSED
- `test_stratified_split_and_reproducibility` — PASSED
- `test_preprocessor_no_nans` — PASSED
- `test_models_beat_baseline_and_return_valid_metrics` — PASSED
- `test_generated_output_artifacts_exist` — PASSED

---

## 6. Experimental Results & Model Comparison

### Dataset Summary
- **Rows × Columns**: `1,000 × 24` (`21` modeling features after dropping `Sample_ID`, `Suitability_Score`, and target)
- **Class Balance**: `Not Suitable`: **577 (57.7%)** | `Suitable`: **423 (42.3%)**
- **Naive Majority-Class Baseline Accuracy**: **57.50%** (on stratified test set, `n = 200`)

### Model Benchmark Table (Sorted by Test ROC-AUC)

| Model | Train Acc | 5-Fold CV ROC-AUC | Test Acc | Precision | Recall | F1-Score | Test ROC-AUC | Best Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | **0.8650** | **0.9236 ± 0.0044** | **0.7900** | **0.7722** | **0.7176** | **0.7439** | **0.8882** | `C=0.1` |
| **Random Forest** | 0.9988 | 0.9182 ± 0.0106 | 0.7650 | 0.7436 | 0.6824 | 0.7117 | 0.8764 | `n_estimators=100, min_samples_leaf=3` |
| **K-Nearest Neighbors** | 1.0000 | 0.8697 ± 0.0166 | 0.7400 | 0.7538 | 0.5765 | 0.6533 | 0.8540 | `n_neighbors=21, weights=distance` |
| **Decision Tree** | 0.8725 | 0.8192 ± 0.0161 | 0.7500 | 0.7059 | 0.7059 | 0.7059 | 0.7984 | `max_depth=5, min_samples_leaf=10` |

### Key Visualizations

#### Confusion Matrices (Test Set, n = 200)
![Confusion Matrices](outputs/figures/05_confusion_matrices.png)

#### Combined ROC Curves
![ROC Curves](outputs/figures/06_roc_curves.png)

#### Feature Importance & Directional Impact
![Random Forest Feature Importance](outputs/figures/07_feature_importance_rf.png)
![Logistic Regression Coefficients](outputs/figures/08_logistic_coefficients.png)

### Why Logistic Regression (`C = 0.1`) Is the Recommended Final Model
- **Best Performance Across Every Test Metric**: Leads on Accuracy (`79.0%`), Precision (`77.2%`), Recall (`71.8%`), F1 (`0.7439`), Test ROC-AUC (`0.8882`), and 5-fold CV ROC-AUC (`0.9236 ± 0.0044`).
- **Lowest Overfitting**: Exhibits only a `7.5%` train-to-test accuracy gap (compared to `23.4%` for Random Forest and `26.0%` for KNN), because the underlying suitability rubric combines soil health and management factors largely additively.
- **Agronomic Interpretability & Speed**: Produces well-calibrated probabilities and transparent directional weights (`+1.80` for Organic Carbon, `+0.84` for pH, `+0.83` for Nitrogen) that extension officers can easily audit.

---

## 7. Viva & Presentation Q&A Cheat Sheet

| Likely Professor Question | Strong, Concise Answer |
| :--- | :--- |
| **1. Why did you drop `Suitability_Score`?** | `Suitability_Score` directly thresholds into the target label at `55.0`. Including it causes target leakage (~99.9% fake accuracy) because the model simply copies the rubric threshold instead of learning from soil and farming features. |
| **2. Why did Logistic Regression beat Random Forest?** | The underlying suitability rubric aggregates soil nutrients, pH, organic carbon, and management history largely additively. On 800 training rows with one-hot encoded categories, L2-regularized Logistic Regression (`C=0.1`) captures that additive boundary with much lower variance than trees (`86.5%` train vs `79.0%` test, vs `99.9%` train for RF). |
| **3. How did you prevent data leakage during scaling/encoding?** | We performed the stratified 80/20 split *first*, then placed `StandardScaler`, `OrdinalEncoder`, and `OneHotEncoder` inside a `sklearn.pipeline.Pipeline`. During both 5-fold CV and final training, transformers are fitted exclusively on training folds. |
| **4. Why is Precision important in organic farming suitability?** | A False Positive recommends an unsuitable (depleted or chemically burdened) field for immediate organic conversion, risking crop failure and financial loss for the farmer. High Precision (`77.2%`) minimizes bad recommendations. |
| **5. Why did KNN have lower Recall (`57.7%`)?** | KNN relies on Euclidean distance. After one-hot encoding `State`, `Soil_Type`, `Crop`, and `Previous_Fertilizer_Usage`, high dimensionality dilutes distances (the curse of dimensionality), hurting minority-class recall. |
| **6. Which soil parameter mattered most, and why?** | **Organic Carbon (`Organic_Carbon_pct`)** — highest RF importance (`25.2%`), highest positive correlation (`r = +0.477`), and largest LR coefficient (`+1.80`). Organic carbon feeds soil microbes, improves moisture retention, and sustains natural nutrient cycling without synthetic fertilizers. |
| **7. Can this model be used directly for NPOP certification?** | No. The dataset is source-calibrated synthetic data for educational modeling. Real-world deployment requires retraining on authenticated lab Soil Health Card records paired with agronomist-verified NPOP conversion audits. |

---

## 8. Limitations & Future Research Roadmap

To evolve this project into a research-grade publication or field tool:
1. **Use Authenticated Soil Health Card Data**:
   - Government of India Soil Health Card (SHC) Portal / India Data Portal (`Soil Health Card / Soil Nutrient Analysis, 2023–2025`).
   - **AgriNet (Mendeley Data, 2026)**: 258 laboratory-tested SHC records from Bareilly, Uttar Pradesh.
   - **Pune Soil Macro Nutrient Dataset (Mendeley Data, 2026)**: SHC-based soil nutrient data from Pune district.
2. **Expert Agronomist Labeling**: Replace synthetic rubric labels with field-verified NPOP transition outcomes and pesticide residue lab tests.
3. **Threshold Tuning & Calibration**: Optimize the decision probability threshold (e.g., `0.55` vs `0.50`) based on farmer risk tolerance (prioritizing Precision to avoid costly failed conversions).
