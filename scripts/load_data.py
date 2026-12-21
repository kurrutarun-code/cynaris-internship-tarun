"""Week 1 Day 4: CLI script to download, cache, validate, and inspect the dataset."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import inspect_dataset, load_dataset
from src.model_utils import load_config


def main() -> None:
    """Load and inspect the real California Housing dataset."""
    cfg = load_config()
    csv_path = cfg["data"]["raw_path"]
    df = load_dataset(csv_path=csv_path, min_rows=cfg["data"]["min_rows"])
    inspect_dataset(df, csv_path=csv_path, save_report=True, verbose=True)


if __name__ == "__main__":
    main()
