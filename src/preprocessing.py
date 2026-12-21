"""Data cleaning, validation, feature/target separation, and train/test splitting."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw housing data by removing duplicates and handling invalid values.

    - Drops exact duplicate rows.
    - Replaces infinite values with NaN.
    - Imputes any missing numeric values with the column median.
    """
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns
    cleaned[numeric_cols] = cleaned[numeric_cols].replace([np.inf, -np.inf], np.nan)

    for col in numeric_cols:
        if cleaned[col].isna().any():
            median_value = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(median_value)

    return cleaned


def split_features_target(
    df: pd.DataFrame,
    target_column: str = "MedHouseVal",
    feature_columns: list[str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate input features (X) and target variable (y)."""
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in dataset.")

    if feature_columns is not None:
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            raise KeyError(f"Feature columns missing from dataset: {missing}")
        X = df[feature_columns].copy()
    else:
        X = df.drop(columns=[target_column]).copy()

    y = df[target_column].copy()
    return X, y


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into reproducible train and test sets."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
