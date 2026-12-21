"""Week 1 Day 1: Environment verification script for the MLOps Capstone."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "results" / "environment_report.json"

REQUIRED_PACKAGES = [
    "mlflow",
    "fastapi",
    "uvicorn",
    "scikit-learn",
    "docker",
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "joblib",
    "pytest",
    "httpx",
    "evidently",
    "dvc",
    "streamlit",
    "pyyaml",
    "plotly",
]


def _run_cli_version(command: list[str]) -> tuple[bool, str]:
    """Run a CLI tool version command safely and return (available, output)."""
    exe = shutil.which(command[0])
    if not exe:
        return False, f"{command[0]} not found on PATH"
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        output = (proc.stdout or proc.stderr).strip().splitlines()
        return proc.returncode == 0 or bool(output), output[0] if output else "unknown version"
    except Exception as exc:
        return False, str(exc)


def _check_venv_active() -> dict[str, object]:
    """Determine whether Python is currently running inside a virtual environment."""
    in_venv = (
        hasattr(sys, "real_prefix")
        or (sys.base_prefix != sys.prefix)
        or bool(os.environ.get("VIRTUAL_ENV"))
    )
    return {
        "active": in_venv,
        "sys_prefix": sys.prefix,
        "sys_base_prefix": sys.base_prefix,
        "virtual_env_var": os.environ.get("VIRTUAL_ENV", ""),
    }


def _check_packages(packages: list[str]) -> list[dict[str, object]]:
    """Inspect installed versions for all required ML and MLOps packages."""
    results: list[dict[str, object]] = []
    for pkg in packages:
        try:
            version = importlib.metadata.version(pkg)
            results.append({"name": pkg, "installed": True, "version": version})
        except importlib.metadata.PackageNotFoundError:
            results.append({"name": pkg, "installed": False, "version": None})
    return results


def main() -> int:
    """Verify Python, Git, Docker, virtual environment, and packages."""
    git_ok, git_version = _run_cli_version(["git", "--version"])
    docker_ok, docker_version = _run_cli_version(["docker", "--version"])
    venv_status = _check_venv_active()
    package_results = _check_packages(REQUIRED_PACKAGES)

    installed_count = sum(1 for p in package_results if p["installed"])
    missing_packages = [p["name"] for p in package_results if not p["installed"]]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "virtual_environment": venv_status,
        "git": {"available": git_ok, "version": git_version},
        "docker": {"available": docker_ok, "version": docker_version},
        "packages_summary": {
            "total_checked": len(package_results),
            "installed": installed_count,
            "missing": missing_packages,
        },
        "packages": package_results,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 68)
    print("CYNARIS AI/ML INTERNSHIP — ENVIRONMENT VERIFICATION REPORT")
    print("=" * 68)
    print(f"Platform          : {report['platform']}")
    print(f"Python Version    : {report['python_version']}")
    print(f"Python Executable : {report['python_executable']}")
    print(f"Virtual Env Active: {'[PASS] YES' if venv_status['active'] else '[WARN] NO'}")
    print(f"Git               : {'[PASS]' if git_ok else '[FAIL]'} {git_version}")
    print(f"Docker            : {'[PASS]' if docker_ok else '[WARN]'} {docker_version}")
    print("\nInstalled Packages:")
    for pkg in package_results:
        status_tag = "[PASS]" if pkg["installed"] else "[FAIL]"
        ver = pkg["version"] or "NOT INSTALLED"
        print(f"  {status_tag} {pkg['name']:<16} {ver}")

    print("-" * 68)
    print(f"Summary: {installed_count}/{len(package_results)} required packages installed.")
    if missing_packages:
        print(f"Missing packages: {', '.join(missing_packages)}")
    print(f"Saved report to: {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    print("=" * 68)

    return 0 if not missing_packages else 1


if __name__ == "__main__":
    raise SystemExit(main())
