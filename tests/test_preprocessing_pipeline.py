"""Automated tests for Week 2 preprocessing pipeline (W2D2–W2D5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from preprocessing.pipeline import (
    PREPROC_CONFIG_PATH,
    SCALER_PATH,
    TARGET_COLUMN,
    load_preprocessing_artifacts,
    preprocess,
)
from scripts.clean_dataset import clean_missing_data
from src.feature_engineering import (
    BASE_FEATURE_COLUMNS,
    ENGINEERED_FEATURE_COLUMNS,
    engineer_features,
    get_engineered_feature_names,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sample_dataset.csv"


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Load a reproducible real slice of California Housing data."""
    return pd.read_csv(DATA_PATH).head(200).copy()


def test_clean_missing_data_imputes_numeric_and_categorical() -> None:
    df = pd.DataFrame(
        {
            "MedInc": [2.0, np.nan, 4.0, 6.0],
            "Region": ["North", None, "North", "South"],
        }
    )
    cleaned, meta = clean_missing_data(df, drop_threshold_pct=40.0)
    assert int(cleaned.isnull().sum().sum()) == 0
    assert cleaned["MedInc"].iloc[1] == pytest.approx(4.0)
    assert cleaned["Region"].iloc[1] == "North"
    assert meta["missing_before"] == 2
    assert meta["missing_after"] == 0


def test_feature_engineering_adds_expected_features_and_handles_zero_div(sample_df: pd.DataFrame) -> None:
    modified = sample_df.copy()
    modified.loc[0, "AveRooms"] = 0.0
    modified.loc[1, "AveOccup"] = 0.0

    engineered = engineer_features(modified)
    for col in ENGINEERED_FEATURE_COLUMNS:
        assert col in engineered.columns
    assert int(engineered.isnull().sum().sum()) == 0
    assert np.isfinite(engineered[ENGINEERED_FEATURE_COLUMNS].to_numpy()).all()
    assert engineered.loc[0, "BedroomsPerRoom"] == 0.0
    assert engineered.loc[1, "RoomsPerPerson"] == 0.0
    assert engineered.loc[1, "EstimatedHouseholds"] == 0.0


def test_preprocess_fit_and_inference_target_separation_and_shapes(
    sample_df: pd.DataFrame, tmp_path: Path
) -> None:
    scaler_file = tmp_path / "scaler.pkl"
    config_file = tmp_path / "preprocessing_config.json"

    train_df, test_df = train_test_split(sample_df, test_size=0.25, random_state=42)
    X_train, y_train = preprocess(
        train_df, fit=True, scaler_path=scaler_file, config_path=config_file
    )
    X_test, y_test = preprocess(
        test_df, fit=False, scaler_path=scaler_file, config_path=config_file
    )

    expected_cols = get_engineered_feature_names()
    assert list(X_train.columns) == expected_cols
    assert list(X_test.columns) == expected_cols
    assert X_train.shape == (len(train_df), len(expected_cols))
    assert X_test.shape == (len(test_df), len(expected_cols))
    assert y_train is not None and y_train.name == TARGET_COLUMN
    assert y_test is not None and y_test.name == TARGET_COLUMN
    assert len(y_train) == len(train_df)
    assert len(y_test) == len(test_df)
    assert int(X_train.isnull().sum().sum()) == 0
    assert int(X_test.isnull().sum().sum()) == 0

    # Target-free inference input should return y=None
    X_inf, y_inf = preprocess(
        test_df[BASE_FEATURE_COLUMNS],
        fit=False,
        scaler_path=scaler_file,
        config_path=config_file,
    )
    assert y_inf is None
    pd.testing.assert_frame_equal(X_inf, X_test)


def test_preprocess_handles_missing_values_at_inference(
    sample_df: pd.DataFrame, tmp_path: Path
) -> None:
    scaler_file = tmp_path / "scaler.pkl"
    config_file = tmp_path / "preprocessing_config.json"

    train_df, test_df = train_test_split(sample_df, test_size=0.2, random_state=42)
    preprocess(train_df, fit=True, scaler_path=scaler_file, config_path=config_file)

    corrupted_test = test_df.copy()
    corrupted_test.iloc[0, corrupted_test.columns.get_loc("MedInc")] = np.nan
    corrupted_test.iloc[1, corrupted_test.columns.get_loc("Population")] = np.inf

    X_test, _ = preprocess(
        corrupted_test, fit=False, scaler_path=scaler_file, config_path=config_file
    )
    assert int(X_test.isnull().sum().sum()) == 0
    assert np.isfinite(X_test.to_numpy()).all()


def test_preprocess_prevents_data_leakage(sample_df: pd.DataFrame, tmp_path: Path) -> None:
    scaler_file = tmp_path / "scaler.pkl"
    config_file = tmp_path / "preprocessing_config.json"

    train_df, test_df = train_test_split(sample_df, test_size=0.25, random_state=42)
    X_train, _ = preprocess(
        train_df, fit=True, scaler_path=scaler_file, config_path=config_file
    )
    scaler, _ = load_preprocessing_artifacts(scaler_file, config_file)
    expected_train_means = scaler.mean_.copy()

    # Extreme shifted test values must NOT alter fitted scaler parameters
    extreme_test = test_df.copy()
    extreme_test["MedInc"] = extreme_test["MedInc"] * 100.0
    preprocess(extreme_test, fit=False, scaler_path=scaler_file, config_path=config_file)
    scaler_after, _ = load_preprocessing_artifacts(scaler_file, config_file)

    np.testing.assert_allclose(scaler_after.mean_, expected_train_means)
    # Training features should have ~0 mean and ~1 std
    np.testing.assert_allclose(X_train.mean().to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(X_train.std(ddof=0).to_numpy(), 1.0, atol=1e-6)


def test_preprocess_invalid_inputs_raise_clear_errors(sample_df: pd.DataFrame) -> None:
    with pytest.raises(TypeError):
        preprocess([1, 2, 3], fit=False)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="empty"):
        preprocess(pd.DataFrame(), fit=False)

    with pytest.raises(ValueError, match="missing required columns"):
        preprocess(sample_df[["MedInc", "HouseAge"]], fit=False)


def test_saved_week2_scaler_artifact_exists_and_is_reusable() -> None:
    assert SCALER_PATH.exists(), f"Expected scaler at {SCALER_PATH}"
    assert PREPROC_CONFIG_PATH.exists(), f"Expected config at {PREPROC_CONFIG_PATH}"
    df = pd.read_csv(DATA_PATH).head(5)[BASE_FEATURE_COLUMNS]
    X_scaled, y = preprocess(df, fit=False)
    assert y is None
    assert X_scaled.shape == (5, len(get_engineered_feature_names()))
    assert int(X_scaled.isnull().sum().sum()) == 0
