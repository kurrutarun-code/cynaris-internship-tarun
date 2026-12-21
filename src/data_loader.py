"""Dataset loading, caching, validation, and inspection for California Housing."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

from src.model_utils import load_config, resolve_path, save_json

EXPECTED_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
DEFAULT_TARGET = "MedHouseVal"
MIN_ROWS = 500


def download_california_housing(output_path: str | Path) -> Path:
    """Download the real California Housing dataset and save it as a CSV file.

    If sklearn's built-in fetch fails (for example due to a proxy or remote URL issue),
    this raises a clear error instead of fabricating fake data.
    """
    target_path = resolve_path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        dataset = fetch_california_housing(as_frame=True)
        df = dataset.frame.copy()
    except Exception as exc:
        # Attempt alternate official GitHub CSV mirror of the exact same California Housing dataset
        alt_url = (
            "https://raw.githubusercontent.com/ageron/handson-ml2/master/"
            "datasets/housing/housing.csv"
        )
        raise RuntimeError(
            f"Failed to download California Housing dataset from scikit-learn ({exc}). "
            f"Please check internet access or download the dataset manually. "
            f"Alternate reference source: {alt_url} (note: column names differ and require mapping)."
        ) from exc

    df.to_csv(target_path, index=False)
    return target_path


def validate_dataset(
    df: pd.DataFrame,
    target_column: str = DEFAULT_TARGET,
    expected_features: list[str] | None = None,
    min_rows: int = MIN_ROWS,
) -> dict[str, Any]:
    """Run basic structural and numerical validation checks on a DataFrame."""
    features = expected_features if expected_features is not None else EXPECTED_FEATURES
    errors: list[str] = []

    if df.empty:
        errors.append("Dataset is empty.")

    if len(df) < min_rows:
        errors.append(f"Dataset has {len(df)} rows; minimum required is {min_rows}.")

    if target_column not in df.columns:
        errors.append(f"Missing required target column: '{target_column}'.")

    missing_features = [col for col in features if col not in df.columns]
    if missing_features:
        errors.append(f"Missing expected feature columns: {missing_features}.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    inf_counts: dict[str, int] = {}
    for col in numeric_cols:
        inf_total = int(np.isinf(df[col]).sum())
        if inf_total > 0:
            inf_counts[col] = inf_total

    missing_values = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    duplicate_rows = int(df.duplicated().sum())

    if inf_counts:
        errors.append(f"Infinite numeric values detected: {inf_counts}.")

    non_numeric_expected = [
        col for col in [*features, target_column]
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric_expected:
        errors.append(f"Expected numeric columns contain non-numeric data: {non_numeric_expected}.")

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": missing_values,
        "total_missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": duplicate_rows,
        "infinite_values": inf_counts,
        "target_column": target_column,
        "target_exists": target_column in df.columns,
    }


def load_dataset(
    csv_path: str | Path | None = None,
    force_download: bool = False,
    min_rows: int = MIN_ROWS,
) -> pd.DataFrame:
    """Load the cached California Housing CSV, downloading it only if missing."""
    cfg = load_config()
    target_path = resolve_path(csv_path if csv_path else cfg["data"]["raw_path"])
    target_col = cfg["data"]["target_column"]
    features = cfg["data"]["feature_columns"]

    if force_download or not target_path.exists():
        download_california_housing(target_path)

    df = pd.read_csv(target_path)
    report = validate_dataset(
        df,
        target_column=target_col,
        expected_features=features,
        min_rows=min_rows,
    )
    if not report["is_valid"]:
        raise ValueError(f"Dataset validation failed: {report['errors']}")
    return df


def inspect_dataset(
    df: pd.DataFrame,
    csv_path: str | Path | None = None,
    save_report: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Print dataset inspection details and optionally save a JSON report."""
    cfg = load_config()
    validation = validate_dataset(
        df,
        target_column=cfg["data"]["target_column"],
        expected_features=cfg["data"]["feature_columns"],
        min_rows=cfg["data"]["min_rows"],
    )

    summary_stats = df.describe().round(4).to_dict()
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": cfg["data"]["dataset_name"],
        "source": "sklearn.datasets.fetch_california_housing",
        "csv_path": str(csv_path if csv_path else cfg["data"]["raw_path"]),
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "validation": validation,
        "preview_head": df.head(5).round(4).to_dict(orient="records"),
        "summary_statistics": summary_stats,
    }

    if verbose:
        print("=" * 65)
        print("DATASET INSPECTION REPORT — CALIFORNIA HOUSING")
        print("=" * 65)
        print(f"Source         : {report['source']}")
        print(f"CSV Path       : {report['csv_path']}")
        print(f"Dataset Shape  : {df.shape}")
        print(f"Rows           : {validation['row_count']}")
        print(f"Columns        : {validation['column_count']}")
        print(f"Column Names   : {validation['columns']}")
        print(f"Target Column  : {validation['target_column']} (exists={validation['target_exists']})")
        print(f"Duplicate Rows : {validation['duplicate_rows']}")
        print(f"Total Missing  : {validation['total_missing_values']}")
        print(f"Infinite Values: {validation['infinite_values'] or 'None'}")
        print(f"Validation     : {'PASSED' if validation['is_valid'] else 'FAILED'}")
        print("\nData Types:")
        for col, dtype in validation["dtypes"].items():
            print(f"  - {col:<12}: {dtype}")
        print("\nMissing Values per Column:")
        for col, cnt in validation["missing_values"].items():
            print(f"  - {col:<12}: {cnt}")
        print("\nFirst 5 Rows:")
        print(df.head(5).to_string())
        print("=" * 65)

    if save_report:
        save_json(report, cfg["results"]["dataset_report_json"])

    return report
