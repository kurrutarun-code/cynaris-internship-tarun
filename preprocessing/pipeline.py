"""Week 2 Day 5: End-to-end, leak-free preprocessing pipeline for California Housing.

Provides the reusable callable ``preprocess(df, fit=False)`` function that validates
input columns, handles missing values, engineers domain features, separates the
target column ``MedHouseVal``, applies ``StandardScaler`` fitted strictly on training
data, and persists/reloads ``models/scaler.pkl`` and ``models/preprocessing_config.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.clean_dataset import clean_missing_data
from src.feature_engineering import (
    BASE_FEATURE_COLUMNS,
    ENGINEERED_FEATURE_COLUMNS,
    engineer_features,
    get_engineered_feature_names,
)

TARGET_COLUMN = "MedHouseVal"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.pkl"
PREPROC_CONFIG_PATH = PROJECT_ROOT / "models" / "preprocessing_config.json"


def validate_input_schema(df: pd.DataFrame, require_target: bool = False) -> None:
    """Validate that input is a non-empty DataFrame with required housing columns."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Input DataFrame is empty; cannot run preprocessing.")

    required = list(BASE_FEATURE_COLUMNS)
    if require_target:
        required.append(TARGET_COLUMN)

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")

    non_numeric = [
        col for col in required
        if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"Expected numeric dtype for columns: {non_numeric}")


def save_preprocessing_artifacts(
    scaler: StandardScaler,
    feature_columns: list[str],
    imputation_values: dict[str, float],
    scaler_path: Path = SCALER_PATH,
    config_path: Path = PREPROC_CONFIG_PATH,
) -> None:
    """Persist the fitted scaler and preprocessing metadata for inference reuse."""
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)

    metadata: dict[str, Any] = {
        "scaler_type": "StandardScaler",
        "scaler_path": scaler_path.relative_to(PROJECT_ROOT).as_posix()
        if scaler_path.is_relative_to(PROJECT_ROOT)
        else str(scaler_path),
        "target_column": TARGET_COLUMN,
        "base_feature_columns": list(BASE_FEATURE_COLUMNS),
        "engineered_feature_columns": list(ENGINEERED_FEATURE_COLUMNS),
        "feature_columns": list(feature_columns),
        "imputation_values": {k: float(v) for k, v in imputation_values.items()},
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_preprocessing_artifacts(
    scaler_path: Path = SCALER_PATH,
    config_path: Path = PREPROC_CONFIG_PATH,
) -> tuple[StandardScaler, dict[str, Any]]:
    """Load the saved scaler and preprocessing metadata from disk."""
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Fitted scaler not found at {scaler_path}. "
            "Run `preprocess(train_df, fit=True)` or `python preprocessing/pipeline.py` first."
        )
    if not config_path.exists():
        raise FileNotFoundError(
            f"Preprocessing config not found at {config_path}. "
            "Run `preprocess(train_df, fit=True)` first."
        )

    scaler = joblib.load(scaler_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return scaler, config


def preprocess(
    df: pd.DataFrame,
    fit: bool = False,
    scaler_path: Path | None = None,
    config_path: Path | None = None,
    save_artifacts: bool = True,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Run the end-to-end preprocessing pipeline on California Housing data.

    Validates input columns, handles missing and infinite values using training
    medians (avoiding leakage), applies domain feature engineering, separates the
    ``MedHouseVal`` target column if present, and scales numeric features with
    ``StandardScaler``. When ``fit=True``, the scaler and imputation statistics
    are fitted on ``df`` and saved to ``models/scaler.pkl`` and
    ``models/preprocessing_config.json``; when ``fit=False``, previously fitted
    artifacts are loaded and applied without refitting.

    Returns ``(X_scaled, y)`` where ``X_scaled`` preserves exact feature column
    names and ordering, and ``y`` is ``None`` for target-free inference inputs.
    """
    active_scaler_path = Path(scaler_path) if scaler_path else SCALER_PATH
    active_config_path = Path(config_path) if config_path else PREPROC_CONFIG_PATH

    validate_input_schema(df, require_target=False)

    has_target = TARGET_COLUMN in df.columns
    y: pd.Series | None = None
    working_df = df.copy()

    # Keep only expected raw columns in deterministic order (ignore unexpected extras safely)
    feature_raw = working_df[BASE_FEATURE_COLUMNS].copy()
    if has_target:
        y = working_df[TARGET_COLUMN].copy()
        if y.isnull().any():
            raise ValueError(f"Target column '{TARGET_COLUMN}' contains missing values.")

    if fit:
        # 1. Fit & apply missing-value imputation on training features only
        cleaned_raw, clean_meta = clean_missing_data(feature_raw, imputation_values=None)
        imputation_values = {
            k: float(v) for k, v in clean_meta["imputation_values"].items()
        }

        # 2. Apply feature engineering
        engineered_df = engineer_features(cleaned_raw)
        ordered_cols = get_engineered_feature_names()
        engineered_df = engineered_df[ordered_cols]

        # Ensure zero NaNs/Infs after engineering before scaling
        engineered_df = engineered_df.replace([np.inf, -np.inf], np.nan)
        for col in ordered_cols:
            if col not in imputation_values:
                median_val = engineered_df[col].median()
                imputation_values[col] = float(median_val) if pd.notna(median_val) else 0.0
            if engineered_df[col].isnull().any():
                engineered_df[col] = engineered_df[col].fillna(imputation_values[col])

        # 3. Fit StandardScaler strictly on training data
        scaler = StandardScaler()
        scaled_values = scaler.fit_transform(engineered_df)

        if save_artifacts:
            save_preprocessing_artifacts(
                scaler=scaler,
                feature_columns=ordered_cols,
                imputation_values=imputation_values,
                scaler_path=active_scaler_path,
                config_path=active_config_path,
            )
    else:
        scaler, meta = load_preprocessing_artifacts(
            scaler_path=active_scaler_path,
            config_path=active_config_path,
        )
        ordered_cols = list(meta["feature_columns"])
        raw_imputations = {
            k: float(v) for k, v in meta["imputation_values"].items() if k in BASE_FEATURE_COLUMNS
        }

        # 1. Impute using ONLY training medians (no data leakage)
        cleaned_raw, _ = clean_missing_data(feature_raw, imputation_values=raw_imputations)

        # 2. Apply the exact same deterministic feature engineering
        engineered_df = engineer_features(cleaned_raw)
        engineered_df = engineered_df[ordered_cols]

        engineered_df = engineered_df.replace([np.inf, -np.inf], np.nan)
        for col in ordered_cols:
            if engineered_df[col].isnull().any():
                engineered_df[col] = engineered_df[col].fillna(
                    float(meta["imputation_values"].get(col, 0.0))
                )

        # 3. Transform using the previously fitted scaler (never fit_transform)
        scaled_values = scaler.transform(engineered_df)

    X_scaled = pd.DataFrame(scaled_values, columns=ordered_cols, index=df.index)
    assert X_scaled.isnull().sum().sum() == 0, "Preprocessed features contain NaN values!"
    return X_scaled, y


def main() -> None:
    """CLI entry point: split dataset, fit on train only, transform test, and report."""
    from sklearn.model_selection import train_test_split

    data_path = PROJECT_ROOT / "data" / "cleaned_dataset.csv"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "sample_dataset.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}.")

    df = pd.read_csv(data_path)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    X_train, y_train = preprocess(train_df, fit=True, save_artifacts=True)
    X_test, y_test = preprocess(test_df, fit=False)

    print("=" * 68)
    print("WEEK 2 DAY 5 — END-TO-END PREPROCESSING PIPELINE")
    print("=" * 68)
    print(f"Source dataset      : {data_path.relative_to(PROJECT_ROOT)}")
    print(f"Input shape         : {df.shape}")
    print(f"X_train shape       : {X_train.shape} | y_train shape: {y_train.shape if y_train is not None else None}")
    print(f"X_test shape        : {X_test.shape} | y_test shape : {y_test.shape if y_test is not None else None}")
    print(f"Missing in X_train  : {int(X_train.isnull().sum().sum())}")
    print(f"Missing in X_test   : {int(X_test.isnull().sum().sum())}")
    print(f"Feature columns ({len(X_train.columns)}): {list(X_train.columns)}")
    print(f"X_train mean range  : [{X_train.mean().min():.6f}, {X_train.mean().max():.6f}]")
    print(f"X_train std range   : [{X_train.std(ddof=0).min():.6f}, {X_train.std(ddof=0).max():.6f}]")
    print(f"Saved scaler        : {SCALER_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Saved preproc cfg   : {PREPROC_CONFIG_PATH.relative_to(PROJECT_ROOT)}")
    print("=" * 68)


if __name__ == "__main__":
    main()
