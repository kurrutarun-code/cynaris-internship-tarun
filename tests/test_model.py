"""Automated tests for the saved baseline model artifact."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import EXPECTED_FEATURES
from src.model_utils import load_config, load_model, resolve_path


def test_model_artifact_exists() -> None:
    cfg = load_config()
    model_path = resolve_path(cfg["model"]["artifact_path"])
    assert model_path.exists(), f"Expected trained model at {model_path}"
    assert model_path.stat().st_size > 0


def test_loaded_model_generates_valid_prediction() -> None:
    model = load_model()
    sample = pd.DataFrame(
        [[8.3252, 41.0, 6.9841, 1.0238, 322.0, 2.5556, 37.88, -122.23]],
        columns=EXPECTED_FEATURES,
    )
    preds = model.predict(sample)
    assert preds.shape == (1,)
    assert np.isfinite(preds[0])
    assert 0.1 <= float(preds[0]) <= 10.0
