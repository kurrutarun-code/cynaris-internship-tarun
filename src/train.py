"""Baseline model training pipeline with MLflow experiment tracking."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.data_loader import load_dataset
from src.evaluate import evaluate_model, format_metrics_table
from src.model_utils import load_config, resolve_path, save_json, save_model
from src.preprocessing import clean_dataset, split_features_target, split_train_test


def _write_training_report(
    report_path: Path,
    payload: dict[str, Any],
    feature_importances: dict[str, float],
) -> None:
    """Generate docs/training_report.md summarizing the latest training run."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    fi_rows = "\n".join(
        f"| `{feat}` | {imp:.4f} |"
        for feat, imp in sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)
    )
    params_rows = "\n".join(
        f"| `{k}` | `{v}` |" for k, v in payload["parameters"].items()
    )
    metrics = payload["metrics"]

    content = f"""# Week 1 Baseline Model Training Report

**Project:** MLOps Capstone: Full Production Pipeline  
**Organization:** Cynaris Solutions Private Limited  
**Generated (UTC):** {payload["timestamp"]}  
**MLflow Experiment:** `{payload["mlflow_experiment"]}`  
**MLflow Run ID:** `{payload["mlflow_run_id"]}`

## 1. Dataset Summary

| Property | Value |
| --- | --- |
| Dataset | California Housing (`sklearn.datasets.fetch_california_housing`) |
| CSV Path | `{payload["dataset_path"]}` |
| Total Rows (after cleaning) | {payload["total_rows"]} |
| Training Rows | {payload["train_rows"]} |
| Testing Rows | {payload["test_rows"]} |
| Feature Count | {payload["feature_count"]} |
| Target Column | `{payload["target_column"]}` |

## 2. Model & Hyperparameters

- **Algorithm:** `{payload["model_name"]}`
- **Artifact Path:** `{payload["model_artifact_path"]}`

| Parameter | Value |
| --- | --- |
{params_rows}

## 3. Evaluation Metrics (Test Set)

| Metric | Value | Interpretation |
| --- | --- | --- |
| **MSE** (Mean Squared Error) | `{metrics["mse"]:.6f}` | Average squared error in ($100k)^2 units |
| **RMSE** (Root Mean Squared Error) | `{metrics["rmse"]:.6f}` | Average prediction error (~${metrics["rmse"] * 100_000:,.0f}) |
| **MAE** (Mean Absolute Error) | `{metrics["mae"]:.6f}` | Median-like average absolute error (~${metrics["mae"] * 100_000:,.0f}) |
| **R2 Score** | `{metrics["r2_score"]:.6f}` | Explains **{metrics["r2_score"] * 100:.2f}%** of variance in house values |

## 4. Feature Importance

| Feature | Importance |
| --- | --- |
{fi_rows}

## 5. MLflow Tracking Details

- **Tracking URI:** `{payload["mlflow_tracking_uri"]}`
- **Experiment Name:** `{payload["mlflow_experiment"]}`
- **Run ID:** `{payload["mlflow_run_id"]}`
- **Logged Artifacts:** Trained scikit-learn model (`model`), saved metrics, and parameters.

## 6. Next Steps (Weeks 2–12)

1. Compare additional algorithms (GradientBoostingRegressor, XGBoost, Ridge).
2. Add cross-validation and hyperparameter tuning.
3. Track dataset versions with DVC and promote winning models in the MLflow Model Registry.
"""
    report_path.write_text(content, encoding="utf-8")


def train_baseline(
    config_path: str | Path | None = None,
    log_to_mlflow: bool = True,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute the full Week 1 baseline training workflow."""
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    mlflow_cfg = cfg["mlflow"]
    results_cfg = cfg["results"]

    # 1. Load & validate dataset
    raw_df = load_dataset(data_cfg["raw_path"], min_rows=data_cfg["min_rows"])
    df = clean_dataset(raw_df)

    # 2. Separate features and target & split reproducibly
    features = data_cfg["feature_columns"]
    target = data_cfg["target_column"]
    X, y = split_features_target(df, target_column=target, feature_columns=features)
    X_train, X_test, y_train, y_test = split_train_test(
        X,
        y,
        test_size=float(data_cfg["test_size"]),
        random_state=int(data_cfg["random_state"]),
    )

    # 3. Build model from config
    params = dict(model_cfg["hyperparameters"])
    model_name = model_cfg["name"]
    model = RandomForestRegressor(**params)

    run_id = "local-no-mlflow"
    db_path = resolve_path("mlflow.db")
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    experiment_name = mlflow_cfg["experiment_name"]

    if log_to_mlflow:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name="week1-baseline-random-forest") as run:
            run_id = run.info.run_id
            model.fit(X_train, y_train)
            metrics, _ = evaluate_model(model, X_test, y_test)

            mlflow.log_params(
                {
                    **params,
                    "model_name": model_name,
                    "dataset_name": data_cfg["dataset_name"],
                    "test_size": data_cfg["test_size"],
                    "train_rows": len(X_train),
                    "test_rows": len(X_test),
                    "feature_count": len(features),
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.set_tags(
                {
                    "project": cfg["project"]["name"],
                    "organization": cfg["project"]["organization"],
                    "week": str(cfg["project"]["week"]),
                    "stage": "baseline",
                }
            )
            try:
                mlflow.sklearn.log_model(
                    sk_model=model,
                    name="model",
                    input_example=X_test.head(3),
                    skops_trusted_types=["sklearn.tree._tree.Tree"],
                )
            except TypeError:
                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="model",
                    input_example=X_test.head(3),
                )
    else:
        model.fit(X_train, y_train)
        metrics, _ = evaluate_model(model, X_test, y_test)

    feature_importances = {
        feat: round(float(imp), 6)
        for feat, imp in zip(features, model.feature_importances_)
    }

    timestamp = datetime.now(timezone.utc).isoformat()
    payload: dict[str, Any] = {
        "timestamp": timestamp,
        "status": "completed",
        "model_name": model_name,
        "model_artifact_path": model_cfg["artifact_path"],
        "dataset_path": data_cfg["raw_path"],
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_count": int(len(features)),
        "feature_columns": features,
        "target_column": target,
        "parameters": params,
        "metrics": metrics,
        "feature_importances": feature_importances,
        "mlflow_tracking_uri": tracking_uri,
        "mlflow_experiment": experiment_name,
        "mlflow_run_id": run_id,
    }

    if save_outputs:
        save_model(model, model_cfg["artifact_path"])
        save_json(payload, results_cfg["metrics_json"])

        row = {
            "timestamp": timestamp,
            "experiment_name": experiment_name,
            "run_id": run_id,
            "model_name": model_name,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "n_estimators": params.get("n_estimators"),
            "max_depth": params.get("max_depth"),
            "random_state": params.get("random_state"),
            "mse": metrics["mse"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2_score": metrics["r2_score"],
        }
        csv_path = resolve_path(results_cfg["week1_csv"])
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        new_row_df = pd.DataFrame([row])
        if csv_path.exists():
            existing_df = pd.read_csv(csv_path)
            combined = pd.concat([existing_df, new_row_df], ignore_index=True)
            combined.to_csv(csv_path, index=False)
        else:
            new_row_df.to_csv(csv_path, index=False)

        _write_training_report(
            resolve_path("docs/training_report.md"),
            payload,
            feature_importances,
        )

    return payload


def main() -> None:
    """CLI entry point for training the baseline RandomForestRegressor model."""
    print("=" * 65)
    print("CYNARIS MLOPS CAPSTONE — WEEK 1 BASELINE MODEL TRAINING")
    print("=" * 65)
    result = train_baseline(log_to_mlflow=True, save_outputs=True)
    print(f"Model Trained    : {result['model_name']}")
    print(f"Train / Test Split: {result['train_rows']} / {result['test_rows']} rows")
    print(f"MLflow Experiment: {result['mlflow_experiment']}")
    print(f"MLflow Run ID    : {result['mlflow_run_id']}")
    print(f"Saved Artifact   : {result['model_artifact_path']}")
    print()
    print(format_metrics_table(result["metrics"]))
    print("=" * 65)


if __name__ == "__main__":
    main()
