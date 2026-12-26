"""Verify all Cynaris AI/ML Internship Week 2 deliverables (W2D1–W2D5)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _check_file(rel_path: str) -> tuple[bool, str]:
    path = PROJECT_ROOT / rel_path
    if path.exists() and path.stat().st_size > 0:
        return True, f"exists ({path.stat().st_size:,} bytes)"
    if path.exists():
        return False, "exists but empty"
    return False, "missing"


def _check_zero_missing(rel_path: str) -> tuple[bool, str]:
    path = PROJECT_ROOT / rel_path
    if not path.exists():
        return False, "missing"
    df = pd.read_csv(path)
    missing = int(df.isnull().sum().sum())
    return missing == 0, f"{df.shape[0]:,} rows x {df.shape[1]} cols, {missing} missing"


def _check_notebook_executed(rel_path: str) -> tuple[bool, str]:
    path = PROJECT_ROOT / rel_path
    if not path.exists():
        return False, "missing"
    nb = json.loads(path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    executed = sum(1 for c in code_cells if c.get("execution_count") is not None)
    return executed == len(code_cells) and len(code_cells) > 0, f"{executed}/{len(code_cells)} code cells executed"


def run_checklist() -> int:
    """Verify every required Week 2 deliverable and print a summary table."""
    checks = [
        ("W2D1", "EDA notebook (executed)", _check_notebook_executed("notebooks/week2_day1_eda.ipynb")),
        ("W2D1", "EDA report markdown", _check_file("docs/week2/eda_report.md")),
        ("W2D1", "EDA distributions plot", _check_file("docs/week2/eda_distributions.png")),
        ("W2D1", "Correlation heatmap plot", _check_file("docs/week2/correlation_heatmap.png")),
        ("W2D2", "Cleaning script", _check_file("scripts/clean_dataset.py")),
        ("W2D2", "Cleaned dataset (0 NaNs)", _check_zero_missing("data/cleaned_dataset.csv")),
        ("W2D2", "Missing data report", _check_file("docs/week2/missing_data_report.md")),
        ("W2D3", "Feature engineering module", _check_file("src/feature_engineering.py")),
        ("W2D3", "Feature engineering notebook", _check_notebook_executed("notebooks/feature_engineering.ipynb")),
        ("W2D3", "Engineered dataset (0 NaNs)", _check_zero_missing("data/engineered_dataset.csv")),
        ("W2D3", "Feature engineering report", _check_file("docs/week2/feature_engineering_report.md")),
        ("W2D4", "Scaling notebook (executed)", _check_notebook_executed("notebooks/scaling.ipynb")),
        ("W2D4", "Fitted scaler artifact", _check_file("models/scaler.pkl")),
        ("W2D4", "Preprocessing metadata JSON", _check_file("models/preprocessing_config.json")),
        ("W2D4", "Scaling report markdown", _check_file("docs/week2/scaling_report.md")),
        ("W2D4", "Scaling comparison plot", _check_file("docs/week2/scaling_comparison.png")),
        ("W2D5", "Preprocessing package init", _check_file("preprocessing/__init__.py")),
        ("W2D5", "Preprocessing pipeline module", _check_file("preprocessing/pipeline.py")),
        ("W2D5", "Preprocessing test suite", _check_file("tests/test_preprocessing_pipeline.py")),
    ]

    passed = 0
    print("=" * 78)
    print("CYNARIS AI/ML INTERNSHIP — WEEK 2 COMPLETION CHECKLIST")
    print("=" * 78)
    for day, label, (ok, detail) in checks:
        status = "[PASS]" if ok else "[FAIL]"
        if ok:
            passed += 1
        print(f"  {status} {day:<4} | {label:<32} | {detail}")
    print("-" * 78)
    print(f"TOTAL: {passed}/{len(checks)} checks passed.")
    print("=" * 78)
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(run_checklist())
