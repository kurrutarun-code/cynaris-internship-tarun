"""Automated tests for dataset loading and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_loader import DEFAULT_TARGET, EXPECTED_FEATURES, load_dataset, validate_dataset
from src.preprocessing import clean_dataset, split_features_target, split_train_test


def test_load_real_dataset_has_minimum_rows() -> None:
    df = load_dataset(min_rows=500)
    assert isinstance(df, pd.DataFrame)
    assert len(df) >= 500
    assert DEFAULT_TARGET in df.columns
    for feature in EXPECTED_FEATURES:
        assert feature in df.columns


def test_validate_dataset_passes_on_real_data() -> None:
    df = load_dataset(min_rows=500)
    report = validate_dataset(df)
    assert report["is_valid"] is True
    assert report["errors"] == []
    assert report["target_exists"] is True


def test_validate_dataset_fails_on_small_or_incomplete_df() -> None:
    tiny_df = pd.DataFrame({"MedInc": [1.0, 2.0], "HouseAge": [10.0, 20.0]})
    report = validate_dataset(tiny_df, min_rows=500)
    assert report["is_valid"] is False
    assert len(report["errors"]) >= 2


def test_clean_dataset_handles_duplicates_and_nans() -> None:
    df = pd.DataFrame({
        "MedInc": [3.0, 3.0, None, 5.0],
        "MedHouseVal": [2.0, 2.0, 3.0, 4.0],
    })
    cleaned = clean_dataset(df)
    assert len(cleaned) == 3
    assert int(cleaned.isna().sum().sum()) == 0


def test_split_features_target_and_train_test() -> None:
    df = load_dataset(min_rows=500)
    X, y = split_features_target(df, target_column=DEFAULT_TARGET, feature_columns=EXPECTED_FEATURES)
    assert list(X.columns) == EXPECTED_FEATURES
    assert y.name == DEFAULT_TARGET
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=0.2, random_state=42)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) + len(X_test) == len(df)


def test_split_features_target_raises_on_missing_target() -> None:
    df = pd.DataFrame({"MedInc": [1.0, 2.0]})
    with pytest.raises(KeyError):
        split_features_target(df, target_column="NonExistent")
