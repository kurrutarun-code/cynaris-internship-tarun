"""Service layer responsible for loading the trained model and running inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.schemas import HousingFeatures
from src.model_utils import load_config, load_model, resolve_path


class ModelService:
    """Encapsulates model loading, readiness checks, and real-time prediction."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.cfg = load_config()
        self.model_path: Path = resolve_path(
            model_path if model_path is not None else self.cfg["model"]["artifact_path"]
        )
        self.model_name: str = self.cfg["model"]["name"]
        self.version: str = self.cfg["project"]["version"]
        self.feature_columns: list[str] = list(self.cfg["data"]["feature_columns"])
        self.model: Any | None = None
        self.load_error: str | None = None

    def load(self) -> bool:
        """Load the joblib model artifact from disk. Returns True on success."""
        try:
            self.model = load_model(self.model_path)
            self.load_error = None
            return True
        except Exception as exc:
            self.model = None
            self.load_error = str(exc)
            return False

    @property
    def is_loaded(self) -> bool:
        """Return True if a trained model is currently loaded in memory."""
        return self.model is not None

    def predict(self, features: HousingFeatures) -> float:
        """Run inference on validated California Housing features."""
        if not self.is_loaded:
            loaded = self.load()
            if not loaded:
                raise RuntimeError(
                    f"Model is not loaded and could not be read from {self.model_path}: {self.load_error}"
                )

        row = features.model_dump()
        input_df = pd.DataFrame([row], columns=self.feature_columns)
        prediction = self.model.predict(input_df)[0]
        return float(prediction)
