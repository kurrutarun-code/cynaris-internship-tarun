"""Verify every Cynaris AI/ML Internship Week 1 deliverable."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _check_file(rel_path: str) -> tuple[bool, str]:
    path = PROJECT_ROOT / rel_path
    if path.exists() and path.stat().st_size > 0:
        return True, f"exists ({path.stat().st_size:,} bytes)"
    if path.exists():
        return False, "exists but empty"
    return False, "missing"


def _check_metrics() -> tuple[bool, str]:
    path = PROJECT_ROOT / "results" / "model_metrics.json"
    if not path.exists():
        return False, "results/model_metrics.json missing"
    data = json.loads(path.read_text(encoding="utf-8"))
    r2 = data.get("metrics", {}).get("r2_score")
    run_id = data.get("mlflow_run_id", "")
    ok = r2 is not None and bool(run_id) and run_id != "local-no-mlflow"
    return ok, f"R2={r2}, MLflow run_id={run_id}"


def _check_dataset_rows() -> tuple[bool, str]:
    path = PROJECT_ROOT / "data" / "sample_dataset.csv"
    if not path.exists():
        return False, "missing"
    with path.open("r", encoding="utf-8") as fh:
        rows = sum(1 for _ in fh) - 1
    return rows >= 500, f"{rows:,} rows"


def run_checklist() -> int:
    """Run all checks and print a structured Week 1 completion summary."""
    checks = [
        ("Day 1", "Environment check script", _check_file("scripts/environment_check.py")),
        ("Day 1", "Environment report JSON", _check_file("results/environment_report.json")),
        ("Day 1", "Python fundamentals exercise", _check_file("scripts/python_fundamentals.py")),
        ("Day 1", "NumPy fundamentals exercise", _check_file("scripts/numpy_fundamentals.py")),
        ("Day 2", "Project structure script", _check_file("scripts/project_structure.py")),
        ("Day 2", "Project structure report", _check_file("results/project_structure.txt")),
        ("Day 2", "Pandas fundamentals exercise", _check_file("scripts/pandas_fundamentals.py")),
        ("Day 3", "Data flow documentation", _check_file("docs/data_flow.md")),
        ("Day 3", "Architecture documentation", _check_file("docs/architecture.md")),
        ("Day 4", "Data loader module", _check_file("src/data_loader.py")),
        ("Day 4", "Real CSV dataset (>= 500 rows)", _check_dataset_rows()),
        ("Day 4", "Dataset inspection report", _check_file("results/dataset_report.json")),
        ("Day 4", "EDA script", _check_file("scripts/eda.py")),
        ("Day 4", "EDA report & charts", _check_file("results/figures/correlation_heatmap.png")),
        ("Day 5", "Training pipeline modules", _check_file("src/train.py")),
        ("Day 5", "Trained model artifact", _check_file("models/baseline_model.joblib")),
        ("Day 5", "Model metrics & MLflow run", _check_metrics()),
        ("Day 5", "Week 1 results CSV", _check_file("results/week1_results.csv")),
        ("Day 5", "Training report markdown", _check_file("docs/training_report.md")),
        ("Day 5", "FastAPI model serving app", _check_file("app/main.py")),
        ("Extra", "Streamlit dark dashboard", _check_file("dashboard.py")),
        ("Extra", "Automated pytest test suite", _check_file("tests/test_api.py")),
        ("Extra", "Week 1 final report", _check_file("docs/week1_report.md")),
        ("Extra", "Project README", _check_file("README.md")),
        ("Extra", "Screenshot evidence", _check_file("docs/week1_output.png")),
    ]

    passed = 0
    print("=" * 72)
    print("CYNARIS AI/ML INTERNSHIP — WEEK 1 COMPLETION CHECKLIST")
    print("=" * 72)
    for day, label, (ok, detail) in checks:
        status = "[PASS]" if ok else "[FAIL]"
        if ok:
            passed += 1
        print(f"  {status} {day:<5} | {label:<32} | {detail}")
    print("-" * 72)
    print(f"TOTAL: {passed}/{len(checks)} checks passed.")
    print("=" * 72)
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(run_checklist())
