"""Automated tests for regression evaluation and training pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_loader import DEFAULT_TARGET, EXPECTED_FEATURES, load_dataset
from src.evaluate import calculate_regression_metrics
from src.preprocessing import clean_dataset, split_features_target, split_train_test
from sklearn.ensemble import RandomForestRegressor


def test_calculate_regression_metrics_exact_match() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0])
    metrics = calculate_regression_metrics(y_true, y_pred)
    assert metrics["mse"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["r2_score"] == 1.0


def test_calculate_regression_metrics_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        calculate_regression_metrics([1.0, 2.0], [1.0])


def test_fast_training_pipeline_produces_valid_metrics() -> None:
    df = clean_dataset(load_dataset(min_rows=500)).head(1000)
    X, y = split_features_target(df, target_column=DEFAULT_TARGET, feature_columns=EXPECTED_FEATURES)
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=10, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = calculate_regression_metrics(y_test, preds)

    assert set(metrics.keys()) == {"mse", "rmse", "mae", "r2_score"}
    assert metrics["mse"] >= 0.0
    assert metrics["rmse"] == pytest.approx(np.sqrt(metrics["mse"]), rel=1e-4)
    assert metrics["mae"] >= 0.0
    assert metrics["r2_score"] > 0.3
