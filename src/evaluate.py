"""Regression model evaluation metrics and reporting helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_regression_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> dict[str, float]:
    """Calculate standard regression evaluation metrics.

    Returns MSE, RMSE, MAE, and R2 Score rounded to 6 decimal places.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_true_arr)} items, y_pred has {len(y_pred_arr)}."
        )
    if len(y_true_arr) == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    return {
        "mse": round(mse, 6),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "r2_score": round(r2, 6),
    }


def evaluate_model(model: Any, X_test: Any, y_test: Any) -> tuple[dict[str, float], np.ndarray]:
    """Generate predictions on test data and calculate regression metrics."""
    predictions = model.predict(X_test)
    metrics = calculate_regression_metrics(y_test, predictions)
    return metrics, predictions


def format_metrics_table(metrics: dict[str, float]) -> str:
    """Return a clean human-readable summary of regression metrics."""
    lines = [
        "Model Evaluation Metrics:",
        f"  - MSE (Mean Squared Error)       : {metrics['mse']:.6f}",
        f"  - RMSE (Root Mean Squared Error) : {metrics['rmse']:.6f}",
        f"  - MAE (Mean Absolute Error)      : {metrics['mae']:.6f}",
        f"  - R2 Score                       : {metrics['r2_score']:.6f}",
    ]
    return "\n".join(lines)
