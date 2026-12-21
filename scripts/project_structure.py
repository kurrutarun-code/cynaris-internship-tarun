"""Week 1 Day 2: Project structure explorer and report generator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "results" / "project_structure.txt"
EXCLUDED_DIRS = {"venv", ".venv", "__pycache__", ".git", ".pytest_cache", "mlruns"}


def count_python_files(root: Path) -> list[Path]:
    """Return all Python files excluding virtual environments and caches."""
    py_files: list[Path] = []
    for path in root.rglob("*.py"):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        py_files.append(path)
    return sorted(py_files)


def build_tree(root: Path, prefix: str = "", max_depth: int = 3, depth: int = 0) -> list[str]:
    """Create a readable ASCII directory tree excluding heavy generated folders."""
    if depth >= max_depth:
        return []
    entries = sorted(
        [
            p for p in root.iterdir()
            if p.name not in EXCLUDED_DIRS
        ],
        key=lambda p: (not p.is_dir(), p.name.lower()),
    )
    lines: list[str] = []
    for idx, entry in enumerate(entries):
        connector = "└── " if idx == len(entries) - 1 else "├── "
        label = f"{entry.name}/" if entry.is_dir() else entry.name
        lines.append(f"{prefix}{connector}{label}")
        if entry.is_dir():
            extension = "    " if idx == len(entries) - 1 else "│   "
            lines.extend(build_tree(entry, prefix + extension, max_depth, depth + 1))
    return lines


def main() -> None:
    """Inspect the project layout and write a readable structure report."""
    top_dirs = sorted(
        [p.name for p in PROJECT_ROOT.iterdir() if p.is_dir() and p.name not in EXCLUDED_DIRS]
    )
    top_files = sorted(
        [p.name for p in PROJECT_ROOT.iterdir() if p.is_file()]
    )
    py_files = count_python_files(PROJECT_ROOT)

    key_components = {
        "Main Application Entry Point": "app.py",
        "FastAPI Application Module": "app/main.py",
        "ML Training Entry Point": "src/train.py",
        "Dataset Loading Module": "src/data_loader.py",
        "Preprocessing Module": "src/preprocessing.py",
        "Evaluation Module": "src/evaluate.py",
        "MLflow Configuration": "configs/config.yaml (section: mlflow)",
        "Environment & Project Settings": "configs/config.yaml",
        "Dashboard Entry Point": "dashboard.py",
    }

    lines = [
        "=" * 68,
        "CYNARIS AI/ML INTERNSHIP — PROJECT STRUCTURE REPORT",
        "=" * 68,
        f"Generated (UTC) : {datetime.now(timezone.utc).isoformat()}",
        f"Project Root    : {PROJECT_ROOT}",
        f"Top Directories : {', '.join(top_dirs)}",
        f"Top-Level Files : {', '.join(top_files)}",
        f"Python Files    : {len(py_files)} (excluding venv and __pycache__)",
        "",
        "Key MLOps Components:",
    ]
    for role, rel_path in key_components.items():
        lines.append(f"  - {role:<32}: {rel_path}")

    lines.append("")
    lines.append("Project Directory Tree:")
    lines.append(f"{PROJECT_ROOT.name}/")
    lines.extend(build_tree(PROJECT_ROOT))
    lines.append("")
    lines.append("Python Source Files:")
    for pf in py_files:
        lines.append(f"  - {pf.relative_to(PROJECT_ROOT).as_posix()}")
    lines.append("=" * 68)

    report = "\n".join(lines)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved report to: {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
