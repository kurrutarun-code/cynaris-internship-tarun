"""Shared utility functions for configuration, paths, and model persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import yaml

# Project root is the parent directory of src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def get_project_root() -> Path:
    """Return the absolute path to the ai-ml-internship project root."""
    return PROJECT_ROOT


def resolve_path(relative_or_absolute: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    path = Path(relative_or_absolute)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML configuration file for the pipeline."""
    path = resolve_path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML configuration format in: {path}")
    return config


def save_model(model: Any, output_path: str | Path | None = None) -> Path:
    """Persist a trained scikit-learn model using joblib."""
    if output_path is None:
        cfg = load_config()
        target = resolve_path(cfg["model"]["artifact_path"])
    else:
        target = resolve_path(output_path)

    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target)
    return target


def load_model(model_path: str | Path | None = None) -> Any:
    """Load a persisted scikit-learn model from disk using joblib."""
    if model_path is None:
        cfg = load_config()
        target = resolve_path(cfg["model"]["artifact_path"])
    else:
        target = resolve_path(model_path)

    if not target.exists():
        raise FileNotFoundError(
            f"Trained model file not found at {target}. Run `python -m src.train` first."
        )
    return joblib.load(target)


def save_json(payload: dict[str, Any], output_path: str | Path) -> Path:
    """Write a dictionary to a formatted UTF-8 JSON file."""
    target = resolve_path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return target


def load_json(input_path: str | Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file and return its contents as a dictionary."""
    target = resolve_path(input_path)
    if not target.exists():
        raise FileNotFoundError(f"JSON file not found: {target}")
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)
