"""
Organic Farming Suitability Classification — End-to-End Reproducible ML Pipeline
==============================================================================
Predicts whether a crop–field combination is Suitable (1) or Not Suitable (0)
for organic farming using the 1,000-instance source-calibrated dataset aligned
with India's Soil Health Card (SHC) framework.

IMPORTANT SCIENTIFIC DISCLOSURE:
    The dataset is source-calibrated synthetic data created for educational use,
    NOT authentic field/laboratory records.

ANTI-LEAKAGE GUARANTEE:
    - `Sample_ID` (unique identifier) and `Suitability_Score` (direct target
      leakage at threshold ~55.0) are strictly dropped before modeling.
    - Stratified 80/20 train-test split is performed BEFORE fitting any scaler
      or encoder; all preprocessing is encapsulated inside sklearn Pipelines.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless figure export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "organic_farming_suitability_1000_source_calibrated.csv"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"
SUMMARY_JSON_PATH = ROOT_DIR / "outputs" / "results_summary.json"

TARGET_COL = "Organic_Farming_Suitability"
LEAKAGE_AND_ID_COLS = ["Sample_ID", "Suitability_Score"]

NUMERICAL_COLS = [
    "pH",
    "Organic_Carbon_pct",
    "Available_N_kg_ha",
    "Available_P_kg_ha",
    "Available_K_kg_ha",
    "Available_S_mg_kg",
    "Available_Zn_mg_kg",
    "Available_Fe_mg_kg",
    "Available_Mn_mg_kg",
    "Available_Cu_mg_kg",
    "Available_B_mg_kg",
    "EC_dS_m",
    "Annual_Rainfall_mm",
    "Mean_Temperature_C",
    "Soil_Moisture_pct",
    "Years_Chemical_Input",
]

ORDINAL_COLS = ["Previous_Pesticide_Usage"]
ORDINAL_CATEGORIES = [["Low", "Moderate", "High"]]

NOMINAL_COLS = [
    "State",
    "Soil_Type",
    "Crop",
    "Previous_Fertilizer_Usage",
]

# Global plotting style
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
    }
)


# ---------------------------------------------------------------------------
# Stage 1: Data Understanding & Validation
# ---------------------------------------------------------------------------
def load_and_validate_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the dataset and validate schema, missing values, and duplicates."""
    df = pd.read_csv(path)
    expected_cols = set(
        LEAKAGE_AND_ID_COLS + NUMERICAL_COLS + ORDINAL_COLS + NOMINAL_COLS + [TARGET_COL]
    )
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected columns: {sorted(missing_cols)}")

    # Strip whitespace from string columns just in case
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    return df


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate feature matrix X and binary target y (Suitable=1, Not Suitable=0).
    Explicitly drops Sample_ID (identifier) and Suitability_Score (target leakage).
    """
    X = df.drop(columns=LEAKAGE_AND_ID_COLS + [TARGET_COL]).copy()
    y = df[TARGET_COL].map({"Not Suitable": 0, "Suitable": 1})
    if y.isna().any():
        raise ValueError("Unexpected target labels found outside {'Suitable', 'Not Suitable'}.")
    return X, y.astype(int)


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train-test split performed strictly BEFORE any preprocessing."""
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


# ---------------------------------------------------------------------------
# Stage 2: Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------
def generate_eda_outputs(df: pd.DataFrame) -> pd.DataFrame:
    """Create EDA figures (01-04) and group comparison table."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df_plot = df.copy()
    df_plot["Target_Binary"] = df_plot[TARGET_COL].map({"Not Suitable": 0, "Suitable": 1})

    # --- Figure 01: Class Balance ---
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = df_plot[TARGET_COL].value_counts()
    order = ["Not Suitable", "Suitable"]
    colors = ["#d95f5f", "#3b9a6c"]
    bars = ax.bar(order, [counts[k] for k in order], color=colors, edgecolor="black", width=0.55)
    for bar in bars:
        h = bar.get_height()
        pct = 100.0 * h / len(df_plot)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 12,
            f"{int(h)} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=11,
        )
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_title("Target Class Distribution: Organic Farming Suitability")
    ax.set_ylabel("Number of Crop–Field Samples")
    ax.set_xlabel("Suitability Class")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_class_balance.png")
    plt.close(fig)

    # --- Figure 02: Key Numerical Distributions by Class ---
    key_features = [
        ("pH", "Soil pH"),
        ("Organic_Carbon_pct", "Organic Carbon (%)"),
        ("EC_dS_m", "Electrical Conductivity (dS/m)"),
        ("Years_Chemical_Input", "Years of Chemical Input"),
        ("Available_N_kg_ha", "Available Nitrogen (kg/ha)"),
        ("Soil_Moisture_pct", "Soil Moisture (%)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    palette = {"Not Suitable": "#d95f5f", "Suitable": "#3b9a6c"}
    for ax, (col, label) in zip(axes.flat, key_features):
        sns.histplot(
            data=df_plot,
            x=col,
            hue=TARGET_COL,
            kde=True,
            palette=palette,
            alpha=0.55,
            ax=ax,
        )
        ax.set_title(label)
        ax.set_xlabel(label)
        ax.set_ylabel("Count")
    fig.suptitle(
        "Distribution of Key Soil, Climate & Farming History Features by Suitability",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_numerical_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 03: Correlation Heatmap ---
    corr_cols = NUMERICAL_COLS + ["Target_Binary"]
    corr = df_plot[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(13, 10.5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap: Numerical Features & Organic Suitability Target")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 04: Suitability Rate by Farming History & Soil Type ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    cat_specs = [
        ("Previous_Fertilizer_Usage", ["Organic", "Mixed", "Chemical"], "Previous Fertilizer Usage"),
        ("Previous_Pesticide_Usage", ["Low", "Moderate", "High"], "Previous Pesticide Usage"),
        ("Soil_Type", sorted(df_plot["Soil_Type"].unique()), "Soil Type"),
    ]
    for ax, (col, order_vals, title) in zip(axes, cat_specs):
        rates = (
            df_plot.groupby(col)["Target_Binary"]
            .mean()
            .reindex(order_vals)
            * 100.0
        )
        bars = ax.bar(rates.index, rates.values, color="#2e7d6b", edgecolor="black", alpha=0.88)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_ylim(0, 105)
        ax.set_title(f"Suitability Rate by {title}")
        ax.set_ylabel("% Suitable Fields")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_suitability_by_history.png", bbox_inches="tight")
    plt.close(fig)

    # --- Table: Group-by Mean & Median Comparison ---
    rows = []
    for col in NUMERICAL_COLS:
        s_vals = df_plot.loc[df_plot["Target_Binary"] == 1, col]
        ns_vals = df_plot.loc[df_plot["Target_Binary"] == 0, col]
        rows.append(
            {
                "Feature": col,
                "Suitable_Mean": round(float(s_vals.mean()), 3),
                "Not_Suitable_Mean": round(float(ns_vals.mean()), 3),
                "Mean_Diff_(S-NS)": round(float(s_vals.mean() - ns_vals.mean()), 3),
                "Suitable_Median": round(float(s_vals.median()), 3),
                "Not_Suitable_Median": round(float(ns_vals.median()), 3),
                "Target_Corr": round(float(df_plot[col].corr(df_plot["Target_Binary"])), 3),
            }
        )
    eda_table = pd.DataFrame(rows).sort_values(
        by="Target_Corr", key=lambda s: s.abs(), ascending=False
    )
    eda_table.to_csv(TABLES_DIR / "eda_group_comparison.csv", index=False)
    return eda_table


# ---------------------------------------------------------------------------
# Stage 3: Preprocessing Pipeline
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """
    Construct a leakage-free ColumnTransformer:
      - StandardScaler for numerical features
      - OrdinalEncoder for Previous_Pesticide_Usage (Low < Moderate < High)
      - OneHotEncoder for nominal categorical features
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_COLS),
            (
                "ord",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ORDINAL_COLS,
            ),
            (
                "nom",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                NOMINAL_COLS,
            ),
        ],
        remainder="drop",
    )


def get_clean_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract readable feature names from a fitted ColumnTransformer."""
    raw_names = preprocessor.get_feature_names_out()
    clean_names = []
    for name in raw_names:
        for prefix in ("num__", "ord__", "nom__"):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        clean_names.append(name)
    return clean_names


# ---------------------------------------------------------------------------
# Stage 4 & 5: Model Training, 5-Fold Stratified CV & Evaluation
# ---------------------------------------------------------------------------
def train_and_evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], float]:
    """Train naive baseline + 4 required models with 5-fold Stratified CV."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Naive Majority-Class Baseline
    dummy = DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)
    dummy.fit(X_train, y_train)
    baseline_acc = float(accuracy_score(y_test, dummy.predict(X_test)))

    model_specs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            {
                "model__n_neighbors": [3, 5, 7, 11, 15, 21],
                "model__weights": ["uniform", "distance"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "model__max_depth": [3, 5, 7, 10, None],
                "model__min_samples_leaf": [1, 5, 10],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [5, 10, None],
                "model__min_samples_leaf": [1, 3, 5],
            },
        ),
    }

    records = []
    artifacts: dict[str, dict[str, Any]] = {}

    for name, (estimator, param_grid) in model_specs.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_pipe = grid.best_estimator_

        y_train_pred = best_pipe.predict(X_train)
        y_test_pred = best_pipe.predict(X_test)
        y_test_proba = best_pipe.predict_proba(X_test)[:, 1]

        best_idx = grid.best_index_
        cv_mean = float(grid.cv_results_["mean_test_score"][best_idx])
        cv_std = float(grid.cv_results_["std_test_score"][best_idx])

        train_acc = float(accuracy_score(y_train, y_train_pred))
        test_acc = float(accuracy_score(y_test, y_test_pred))
        prec = float(precision_score(y_test, y_test_pred, zero_division=0))
        rec = float(recall_score(y_test, y_test_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_test_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_test_proba))
        cm = confusion_matrix(y_test, y_test_pred)

        clean_params = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}

        records.append(
            {
                "Model": name,
                "Train_Accuracy": round(train_acc, 4),
                "CV_ROC_AUC_Mean": round(cv_mean, 4),
                "CV_ROC_AUC_Std": round(cv_std, 4),
                "Test_Accuracy": round(test_acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1_Score": round(f1, 4),
                "ROC_AUC": round(roc_auc, 4),
                "Best_Params": json.dumps(clean_params),
            }
        )

        artifacts[name] = {
            "pipeline": best_pipe,
            "y_pred": y_test_pred,
            "y_proba": y_test_proba,
            "cm": cm,
            "roc_auc": roc_auc,
            "best_params": clean_params,
        }

    results_df = pd.DataFrame(records).sort_values(by="ROC_AUC", ascending=False).reset_index(drop=True)
    return results_df, artifacts, baseline_acc


def save_evaluation_plots(
    y_test: pd.Series,
    artifacts: dict[str, dict[str, Any]],
) -> None:
    """Save 2x2 Confusion Matrices (05) and Combined ROC Curves (06)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # --- Figure 05: Confusion Matrices (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    model_order = [
        "Logistic Regression",
        "K-Nearest Neighbors",
        "Decision Tree",
        "Random Forest",
    ]
    labels = ["Not Suitable (0)", "Suitable (1)"]
    for ax, name in zip(axes.flat, model_order):
        cm = artifacts[name]["cm"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            annot_kws={"size": 13, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(f"{name}")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
    fig.suptitle("Confusion Matrices Across All 4 Classifiers (Test Set, n=200)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 06: Combined ROC Curves ---
    fig, ax = plt.subplots(figsize=(8, 6.2))
    colors = {
        "Logistic Regression": "#1f77b4",
        "K-Nearest Neighbors": "#ff7f0e",
        "Decision Tree": "#d62728",
        "Random Forest": "#2ca02c",
    }
    for name in model_order:
        fpr, tpr, _ = roc_curve(y_test, artifacts[name]["y_proba"])
        auc_val = artifacts[name]["roc_auc"]
        ax.plot(fpr, tpr, lw=2.3, color=colors[name], label=f"{name} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.4, label="Random Chance (AUC = 0.5000)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves Comparison — Organic Farming Suitability")
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_roc_curves.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stage 6: Feature Importance & Directional Explainability
# ---------------------------------------------------------------------------
def save_explainability_outputs(artifacts: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Export RF feature importances (07), LR directional coefficients (08), and CSV."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Random Forest Feature Importances
    rf_pipe = artifacts["Random Forest"]["pipeline"]
    feature_names = get_clean_feature_names(rf_pipe.named_steps["preprocessor"])
    rf_importances = rf_pipe.named_steps["model"].feature_importances_

    fi_df = (
        pd.DataFrame({"Feature": feature_names, "RF_Importance": rf_importances})
        .sort_values(by="RF_Importance", ascending=False)
        .reset_index(drop=True)
    )

    # Logistic Regression Coefficients (same feature ordering)
    lr_pipe = artifacts["Logistic Regression"]["pipeline"]
    lr_coefs = lr_pipe.named_steps["model"].coef_[0]
    lr_df = pd.DataFrame({"Feature": feature_names, "LR_Coefficient": lr_coefs})

    combined_fi = fi_df.merge(lr_df, on="Feature", how="left")
    combined_fi.to_csv(TABLES_DIR / "feature_importance.csv", index=False)

    # --- Figure 07: Top 10 Random Forest Feature Importances ---
    top10_rf = fi_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(top10_rf["Feature"], top10_rf["RF_Importance"], color="#2e7d6b", edgecolor="black")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.003, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, top10_rf["RF_Importance"].max() * 1.18)
    ax.set_title("Top 10 Most Important Features (Random Forest)")
    ax.set_xlabel("Gini Importance Score")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_feature_importance_rf.png")
    plt.close(fig)

    # --- Figure 08: Top Positive & Negative Logistic Regression Coefficients ---
    lr_sorted = lr_df.sort_values(by="LR_Coefficient")
    top_neg = lr_sorted.head(6)
    top_pos = lr_sorted.tail(6)
    lr_plot = pd.concat([top_neg, top_pos], ignore_index=True)

    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    colors = ["#d95f5f" if c < 0 else "#3b9a6c" for c in lr_plot["LR_Coefficient"]]
    ax.barh(lr_plot["Feature"], lr_plot["LR_Coefficient"], color=colors, edgecolor="black")
    ax.axvline(0, color="black", linewidth=1.0)
    ax.set_title("Directional Feature Impact (Top Positive & Negative Logistic Regression Coefficients)")
    ax.set_xlabel("Standardized Log-Odds Coefficient (+ favors Suitable, - favors Not Suitable)")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_logistic_coefficients.png")
    plt.close(fig)

    return combined_fi


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def run_all() -> dict[str, Any]:
    """Execute the full 6-stage pipeline and persist all tables, figures, and JSON summary."""
    print("=" * 72)
    print("Organic Farming Suitability Classification — Reproducible ML Pipeline")
    print("=" * 72)

    df = load_and_validate_data()
    print(f"[Stage 1] Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"          Missing values: {int(df.isna().sum().sum())} | Duplicate rows: {int(df.duplicated().sum())}")

    # Verify target leakage proof before dropping
    s_min = float(df.loc[df[TARGET_COL] == "Suitable", "Suitability_Score"].min())
    ns_max = float(df.loc[df[TARGET_COL] == "Not Suitable", "Suitability_Score"].max())
    print(f"          Leakage Check -> Suitable min score={s_min}, Not Suitable max score={ns_max}")
    print(f"          Dropping {LEAKAGE_AND_ID_COLS} before modeling.")

    eda_table = generate_eda_outputs(df)
    print(f"[Stage 2] Generated 4 EDA figures and eda_group_comparison.csv ({len(eda_table)} features).")

    X, y = prepare_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(
        f"[Stage 3] Stratified 80/20 split: Train={len(X_train)} "
        f"(Suitable={y_train.mean()*100:.1f}%), Test={len(X_test)} "
        f"(Suitable={y_test.mean()*100:.1f}%)"
    )

    results_df, artifacts, baseline_acc = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    results_df.to_csv(TABLES_DIR / "model_comparison.csv", index=False)
    print(f"[Stage 4-5] Naive Majority Baseline Accuracy: {baseline_acc:.4f}")
    print("\nModel Comparison Table (sorted by Test ROC-AUC):")
    print(results_df.drop(columns=["Best_Params"]).to_string(index=False))

    save_evaluation_plots(y_test, artifacts)
    fi_df = save_explainability_outputs(artifacts)
    print("\n[Stage 6] Top 5 Random Forest Predictors:")
    print(fi_df.head(5).to_string(index=False))

    summary = {
        "dataset_rows": int(df.shape[0]),
        "dataset_cols": int(df.shape[1]),
        "class_balance": df[TARGET_COL].value_counts().to_dict(),
        "leakage_proof": {
            "dropped_columns": LEAKAGE_AND_ID_COLS,
            "suitable_min_score": s_min,
            "not_suitable_max_score": ns_max,
        },
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positive_rate": round(float(y_train.mean()), 4),
            "test_positive_rate": round(float(y_test.mean()), 4),
        },
        "naive_baseline_accuracy": round(baseline_acc, 4),
        "model_results": results_df.to_dict(orient="records"),
        "confusion_matrices": {
            name: artifacts[name]["cm"].tolist() for name in artifacts
        },
        "top_10_rf_features": fi_df.head(10).to_dict(orient="records"),
    }
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {SUMMARY_JSON_PATH}")
    return summary


if __name__ == "__main__":
    run_all()
