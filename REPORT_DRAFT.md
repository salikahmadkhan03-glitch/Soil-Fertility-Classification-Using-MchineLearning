# Organic Farming Suitability Classification Using Machine Learning
**Academic Project Report Draft**

---

## Abstract
Transitioning conventional farmland to organic agriculture carries substantial agronomic and economic risk when soils are depleted of organic matter or carry residual effects of long-term synthetic chemical inputs. This project develops and evaluates a reproducible, leakage-free supervised binary classification pipeline to predict whether a given crop–field combination is **Suitable (1)** or **Not Suitable (0)** for organic farming using 1,000 instances of soil chemistry, macro/micronutrient, climate, and historical farming management data aligned with India's Soil Health Card (SHC) framework. Four classification algorithms—**Logistic Regression**, **K-Nearest Neighbors (KNN)**, **Decision Tree**, and **Random Forest**—were trained on an identical stratified 80/20 split with 5-fold stratified cross-validation. After preventing severe target leakage by excluding the derived `Suitability_Score` column, **Logistic Regression (`C = 0.1`)** achieved the highest generalization performance (**Test Accuracy = 79.0%**, **F1-Score = 0.7439**, **ROC-AUC = 0.8882**, **5-Fold CV ROC-AUC = 0.9236 ± 0.0044**), outperforming the 57.5% majority baseline by +21.5 percentage points with the lowest overfitting gap. Feature importance and coefficient analysis confirm **Organic Carbon (%)**, **Soil pH**, **Available Nitrogen**, **Phosphorus**, **Sulphur**, **Potassium**, and **previous fertilizer/chemical usage history** as the dominant predictors.

> **Mandatory Scientific Disclosure**: As documented in `organic_farming_dataset_README.txt`, the dataset (`organic_farming_suitability_1000_source_calibrated.csv`) is **source-calibrated synthetic data** created for educational machine learning instruction using realistic variable ranges aligned with India's Soil Health Card programme. It is **not** a collection of authentic field/laboratory measurements and does not represent an official NPOP certification or legal standard.

---

## 1. Introduction & Domain Context

### 1.1 Organic Farming & India's NPOP Framework
Organic farming eliminates synthetic fertilizers and chemical pesticides, relying instead on natural soil microbial ecosystems, biological pest control, green manuring, and crop rotation. In India, organic certification is governed by the **National Programme for Organic Production (NPOP)** under APEDA (Ministry of Commerce & Industry). A core requirement of NPOP is a mandatory **2–3 year conversion (transition) period** after ceasing synthetic chemical inputs, during which soil health is rebuilt and chemical residues dissipate before produce can be certified organic.

### 1.2 Role of Soil Chemistry & Soil Health Card (SHC) Indicators
The Government of India's **Soil Health Card (SHC)** scheme tests 12 key soil parameters: pH, Electrical Conductivity (EC), Organic Carbon (OC), macronutrients (N, P, K), secondary nutrient Sulphur (S), and micronutrients (Zn, Fe, Mn, Cu, B).
- **Soil pH (ideally 6.0–7.5)**: Governs chemical availability of nutrients and survival of beneficial soil microbes (e.g., *Rhizobium*, mycorrhizal fungi).
- **Organic Carbon (OC)**: Serves as the primary energy source for soil microorganisms and directly improves water retention, soil structure, and natural nutrient cycling.
- **Electrical Conductivity (EC)**: Measures soil salinity; elevated EC causes osmotic stress that organic crops cannot buffer with synthetic inputs.
- **Farming History**: Extended years of synthetic fertilizer and heavy pesticide application suppress microbial biodiversity and leave chemical residues, making immediate organic transition risky.

### 1.3 Project Objective
Build a reproducible, supervised binary classification pipeline that predicts `Organic_Farming_Suitability` (`Suitable` = 1, `Not Suitable` = 0), rigorously compares four required ML algorithms across six evaluation metrics, and explains the agronomic drivers behind predictions.

---

## 2. Literature Review Pointers
For the full college report, cite peer-reviewed works across three themes:
1. **ML in Soil Fertility Classification**: Studies applying Random Forest, SVM, KNN, and Decision Trees to Indian Soil Health Card datasets (N, P, K, pH, EC, OC) to classify soil fertility grades (Low/Medium/High).
2. **Crop Recommendation & Precision Agriculture**: Ensemble and linear models combining soil nutrients with climate indicators (rainfall, temperature, moisture) for site-specific crop advisories.
3. **Explainable AI (XAI) in Agronomy**: Growing emphasis on interpretable models (Logistic Regression coefficients, Random Forest feature importance, SHAP) so agricultural extension officers can validate predictions against domain science.

---

## 3. Dataset Description & Target Leakage Audit

### 3.1 Schema Overview
- **Instances**: 1,000 rows × 24 columns (`0` missing values, `0` duplicate rows).
- **Class Distribution**: `Not Suitable`: **577 (57.7%)**, `Suitable`: **423 (42.3%)** — moderately balanced.

| Category | Features | Count | Role in Organic Farming |
| :--- | :--- | :---: | :--- |
| **Identifier (Dropped)** | `Sample_ID` | 1 | Unique row ID; non-predictive |
| **Leakage Column (Dropped)** | `Suitability_Score` | 1 | Direct rubric score (`>= 55.0` -> Suitable) |
| **Location, Soil & Crop** | `State`, `Soil_Type`, `Crop` | 3 | Regional climate, water retention, crop nutrient demand |
| **Soil Chemistry** | `pH`, `EC_dS_m`, `Organic_Carbon_pct` | 3 | Microbial viability, salinity, humus richness |
| **Macro & Micro Nutrients** | `Available_N/P/K_kg_ha`, `Available_S/Zn/Fe/Mn/Cu/B_mg_kg` | 9 | Baseline fertility without synthetic boosters |
| **Climate & Water** | `Annual_Rainfall_mm`, `Mean_Temperature_C`, `Soil_Moisture_pct` | 3 | Drought, heat, and waterlogging stress |
| **Farming History** | `Previous_Fertilizer_Usage`, `Previous_Pesticide_Usage`, `Years_Chemical_Input` | 3 | Chemical residue & microbial degradation risk |
| **Target** | `Organic_Farming_Suitability` | 1 | Binary label (`Suitable` = 1, `Not Suitable` = 0) |

### 3.2 Critical Target Leakage Prevention
Exploratory auditing revealed that `Suitability_Score` directly partitions the target label at **55.0** (`Not Suitable`: `4.5–55.0`; `Suitable`: `55.0–89.3`). Including `Suitability_Score` in the feature matrix `X` would cause severe **target leakage**, allowing any classifier to trivially achieve ~99.9% accuracy without learning agronomic relationships. Both `Sample_ID` and `Suitability_Score` were strictly dropped prior to modeling, leaving **21 legitimate predictors**.

---

## 4. Methodology (6-Stage Reproducible Workflow)

1. **Data Understanding & Cleaning**: Automated schema validation, missing/duplicate verification, class balance audit, and target leakage removal (`src/run_pipeline.py`).
2. **Exploratory Data Analysis (EDA)**: Histograms with KDE overlays (`02_numerical_distributions.png`), correlation heatmap (`03_correlation_heatmap.png`), categorical suitability rate charts (`04_suitability_by_history.png`), and class-wise summary table (`outputs/tables/eda_group_comparison.csv`).
3. **Strict Anti-Leakage Preprocessing**:
   - **Stratified 80/20 Split** (`800` train / `200` test, `random_state=42`, preserving 42.3% Suitable rate) performed **before** any transformation.
   - `ColumnTransformer` encapsulated inside `sklearn.pipeline.Pipeline` (fitted exclusively on training folds):
     - `StandardScaler()` on all 16 numerical features (essential for Logistic Regression and KNN).
     - `OrdinalEncoder(categories=[["Low", "Moderate", "High"]])` on `Previous_Pesticide_Usage`.
     - `OneHotEncoder(handle_unknown="ignore")` on `State`, `Soil_Type`, `Crop`, and `Previous_Fertilizer_Usage`.
4. **Model Training & 5-Fold Stratified Cross-Validation**:
   - Benchmark against a **Naive Majority-Class Baseline** (`DummyClassifier`, 57.5% accuracy).
   - Hyperparameter tuning via `GridSearchCV` (5-fold `StratifiedKFold`, scoring = `roc_auc`) for Logistic Regression, KNN, Decision Tree, and Random Forest.
5. **Evaluation**: Side-by-side comparison across all 6 required metrics (Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC) plus Train-vs-Test gap analysis.
6. **Explainability**: Random Forest Gini feature importances paired with Logistic Regression standardized log-odds coefficients for directional interpretation.

---

## 5. Experimental Results & Discussion

### 5.1 Key EDA Findings
- **Organic Carbon** has the strongest separation between classes: Suitable fields average **0.918%** vs **0.583%** for Not Suitable (`r = +0.477`).
- **Soil pH** (`7.15` vs `6.74`, `r = +0.270`), **Available N** (`284.3` vs `240.5 kg/ha`, `r = +0.237`), and **Available P** (`33.5` vs `26.7 kg/ha`, `r = +0.200`) are significantly higher in Suitable fields.
- **Years of Chemical Input** is lower in Suitable fields (`4.71` vs `5.62` years, `r = -0.111`).

### 5.2 Model Comparison Table (Test Set, n = 200; Naive Baseline = 57.5%)

| Model | Train Acc | 5-Fold CV ROC-AUC | Test Acc | Precision | Recall | F1-Score | Test ROC-AUC | Best Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | **0.8650** | **0.9236 ± 0.0044** | **0.7900** | **0.7722** | **0.7176** | **0.7439** | **0.8882** | `C=0.1` |
| Random Forest | 0.9988 | 0.9182 ± 0.0106 | 0.7650 | 0.7436 | 0.6824 | 0.7117 | 0.8764 | `n_estimators=100, min_samples_leaf=3` |
| K-Nearest Neighbors | 1.0000 | 0.8697 ± 0.0166 | 0.7400 | 0.7538 | 0.5765 | 0.6533 | 0.8540 | `n_neighbors=21, weights=distance` |
| Decision Tree | 0.8725 | 0.8192 ± 0.0161 | 0.7500 | 0.7059 | 0.7059 | 0.7059 | 0.7984 | `max_depth=5, min_samples_leaf=10` |

*Visualizations generated in `outputs/figures/`:*
- Confusion Matrices: `outputs/figures/05_confusion_matrices.png`
- Combined ROC Curves: `outputs/figures/06_roc_curves.png`

### 5.3 Confusion Matrix Analysis (Test Set, n = 200)
- **Logistic Regression**: `TN = 97`, `FP = 18`, `FN = 24`, `TP = 61` — achieves the highest True Positives while keeping False Positives low (`18`), minimizing the risk of recommending unsuitable fields for immediate organic conversion.
- **KNN**: Lowest False Positives (`16`) but highest False Negatives (`36`, Recall = `57.65%`), as distance-based neighborhoods degrade across one-hot encoded categorical dimensions.

---

## 6. Feature Importance & Final Model Justification

### 6.1 Top Predictors (Random Forest Importance & Logistic Regression Direction)
1. **Organic Carbon (`Organic_Carbon_pct`)**: RF Importance = `0.2524`, LR Coef = `+1.799` (strongest positive driver)
2. **Soil pH (`pH`)**: RF Importance = `0.1051`, LR Coef = `+0.837`
3. **Available Nitrogen (`Available_N_kg_ha`)**: RF Importance = `0.0789`, LR Coef = `+0.835`
4. **Available Sulphur (`Available_S_mg_kg`)**: RF Importance = `0.0597`, LR Coef = `+0.497`
5. **Available Phosphorus (`Available_P_kg_ha`)**: RF Importance = `0.0535`, LR Coef = `+0.594`
6. **Available Potassium (`Available_K_kg_ha`)**: RF Importance = `0.0462`, LR Coef = `+0.440`

*(See `outputs/figures/07_feature_importance_rf.png` and `outputs/figures/08_logistic_coefficients.png`.)*

### 6.2 Final Model Selection: Logistic Regression (`C = 0.1`)
Although Random Forest is often assumed to dominate tabular tasks, empirical evaluation demonstrates that **Logistic Regression (`C = 0.1`)** is the superior model for this dataset:
- **Best Performance Across All Metrics**: Highest Test Accuracy (`79.0%`), Precision (`77.2%`), Recall (`71.8%`), F1-Score (`0.7439`), Test ROC-AUC (`0.8882`), and 5-Fold CV ROC-AUC (`0.9236 ± 0.0044`).
- **Lowest Overfitting**: Train-to-Test accuracy gap is only `7.5%` (vs `23.4%` for Random Forest and `26.0%` for KNN), because the underlying suitability rubric combines soil health and management indicators largely additively.
- **Operational Interpretability**: Fast training/inference, well-calibrated probabilities, and transparent directional coefficients that agronomists can directly inspect and trust.

---

## 7. Limitations & Future Work
1. **Synthetic Data Limitation**: The dataset is source-calibrated synthetic data; real-world field adoption requires retraining on authenticated laboratory records.
2. **Authentic Data Sources for Research-Grade Extension**:
   - Government of India Soil Health Card (SHC) Portal / India Data Portal (2023–2025).
   - AgriNet (Mendeley Data, 2026): 258 lab-tested SHC records from Bareilly, Uttar Pradesh.
   - Pune District Soil Macro Nutrient Dataset (Mendeley Data, 2026).
3. **Expert Labeling Protocol**: Replace rubric-derived labels with agronomist-verified NPOP transition readiness assessments and incorporate multi-year soil residue time-series data.
