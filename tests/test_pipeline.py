"""
Automated Verification Suite for Organic Farming Suitability Classification.
Validates data integrity, anti-leakage guarantees, stratified splits,
model performance, output artifacts, and deterministic reproducibility.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure src/ is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.run_pipeline import (
    FIGURES_DIR,
    LEAKAGE_AND_ID_COLS,
    RANDOM_STATE,
    SUMMARY_JSON_PATH,
    TABLES_DIR,
    TARGET_COL,
    build_preprocessor,
    load_and_validate_data,
    prepare_features_and_target,
    split_data,
    train_and_evaluate_models,
)


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return load_and_validate_data()


def test_dataset_schema_and_cleanliness(dataset: pd.DataFrame) -> None:
    """Dataset must have 1,000 rows, 24 columns, 0 missing values, and binary labels."""
    assert dataset.shape == (1000, 24)
    assert int(dataset.isna().sum().sum()) == 0
    assert int(dataset.duplicated().sum()) == 0
    assert set(dataset[TARGET_COL].unique()) == {"Suitable", "Not Suitable"}


def test_target_leakage_columns_excluded(dataset: pd.DataFrame) -> None:
    """Sample_ID and Suitability_Score must never enter the model feature matrix X."""
    X, y = prepare_features_and_target(dataset)
    for forbidden in LEAKAGE_AND_ID_COLS + [TARGET_COL]:
        assert forbidden not in X.columns
    assert X.shape == (1000, 21)
    assert set(y.unique()) == {0, 1}


def test_stratified_split_and_reproducibility(dataset: pd.DataFrame) -> None:
    """80/20 stratified split must preserve class balance and be deterministic."""
    X, y = prepare_features_and_target(dataset)
    X_train_1, X_test_1, y_train_1, y_test_1 = split_data(X, y, random_state=RANDOM_STATE)
    X_train_2, X_test_2, y_train_2, y_test_2 = split_data(X, y, random_state=RANDOM_STATE)

    assert len(X_train_1) == 800
    assert len(X_test_1) == 200
    assert abs(y_train_1.mean() - y_test_1.mean()) < 0.01
    assert X_train_1.index.equals(X_train_2.index)
    assert X_test_1.index.equals(X_test_2.index)


def test_preprocessor_no_nans(dataset: pd.DataFrame) -> None:
    """Preprocessor fitted strictly on training data must transform cleanly without NaNs."""
    X, y = prepare_features_and_target(dataset)
    X_train, X_test, _, _ = split_data(X, y)

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    assert X_train_t.shape[0] == 800
    assert X_test_t.shape[0] == 200
    assert X_train_t.shape[1] == X_test_t.shape[1]
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()


def test_models_beat_baseline_and_return_valid_metrics(dataset: pd.DataFrame) -> None:
    """All 4 required classifiers must beat the majority baseline with valid metrics."""
    X, y = prepare_features_and_target(dataset)
    X_train, X_test, y_train, y_test = split_data(X, y)

    results_df, artifacts, baseline_acc = train_and_evaluate_models(
        X_train, X_test, y_train, y_test
    )

    expected_models = {
        "Logistic Regression",
        "K-Nearest Neighbors",
        "Decision Tree",
        "Random Forest",
    }
    assert set(results_df["Model"]) == expected_models
    assert 0.55 <= baseline_acc <= 0.60

    metric_cols = ["Train_Accuracy", "CV_ROC_AUC_Mean", "Test_Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
    assert not results_df[metric_cols].isna().any().any()

    for _, row in results_df.iterrows():
        assert row["Test_Accuracy"] > baseline_acc, f"{row['Model']} failed to beat naive baseline"
        assert 0.5 < row["ROC_AUC"] <= 1.0
        assert 0.0 < row["F1_Score"] <= 1.0

    for name, art in artifacts.items():
        proba = art["y_proba"]
        assert np.all((proba >= 0.0) & (proba <= 1.0)), f"{name} probabilities out of [0, 1]"
        assert art["cm"].shape == (2, 2)
        assert int(art["cm"].sum()) == 200


def test_generated_output_artifacts_exist() -> None:
    """Verify all 8 figures, 3 CSV tables, and JSON summary exist and are non-empty."""
    expected_figures = [
        "01_class_balance.png",
        "02_numerical_distributions.png",
        "03_correlation_heatmap.png",
        "04_suitability_by_history.png",
        "05_confusion_matrices.png",
        "06_roc_curves.png",
        "07_feature_importance_rf.png",
        "08_logistic_coefficients.png",
    ]
    for fname in expected_figures:
        fpath = FIGURES_DIR / fname
        assert fpath.exists(), f"Missing figure: {fpath}"
        assert fpath.stat().st_size > 10_000, f"Figure appears empty/corrupt: {fpath}"

    expected_tables = [
        "eda_group_comparison.csv",
        "model_comparison.csv",
        "feature_importance.csv",
    ]
    for tname in expected_tables:
        tpath = TABLES_DIR / tname
        assert tpath.exists(), f"Missing table: {tpath}"
        df_t = pd.read_csv(tpath)
        assert len(df_t) > 0, f"Table is empty: {tpath}"

    assert SUMMARY_JSON_PATH.exists()
    summary = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    assert summary["dataset_rows"] == 1000
    assert len(summary["model_results"]) == 4
