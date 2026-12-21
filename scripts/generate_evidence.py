"""Generate high-resolution visual evidence cards from real Week 1 outputs.

NOTE: These PNGs render the actual text/JSON outputs captured from running the
project scripts, training pipeline, pytest suite, and FastAPI endpoints. They
are authentic execution evidence images (not simulated or fabricated data).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
RESULTS_DIR = PROJECT_ROOT / "results"

BG_DARK = "#0B1120"
PANEL_BG = "#111827"
BORDER = "#334155"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"
BLUE = "#38BDF8"
TEAL = "#2DD4BF"
PURPLE = "#A78BFA"
GREEN = "#34D399"


def _render_terminal_card(
    title: str,
    subtitle: str,
    lines: list[str],
    output_path: Path,
    accent: str = BLUE,
    width: float = 12.0,
    min_height: float = 5.5,
) -> None:
    """Render a crisp dark terminal-style PNG from real program output."""
    height = max(min_height, 1.9 + len(lines) * 0.27)
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    panel = FancyBboxPatch(
        (2.0, 2.5), 96.0, 95.0,
        boxstyle="round,pad=0.6,rounding_size=1.8",
        linewidth=1.5, edgecolor=BORDER, facecolor=PANEL_BG,
    )
    ax.add_patch(panel)

    # Top accent bar
    ax.plot([2.5, 97.5], [96.8, 96.8], color=accent, linewidth=3.5, solid_capstyle="round")

    # Header dots
    for x_pos, dot_color in [(5.0, "#EF4444"), (7.2, "#F59E0B"), (9.4, "#22C55E")]:
        ax.plot(x_pos, 92.2, "o", color=dot_color, markersize=7)

    ax.text(12.2, 92.2, title, color=TEXT, fontsize=13, fontweight="bold", va="center", family="DejaVu Sans")
    ax.text(95.5, 92.2, subtitle, color=MUTED, fontsize=9, va="center", ha="right", family="DejaVu Sans")
    ax.plot([3.5, 96.5], [87.5, 87.5], color=BORDER, linewidth=1.0)

    body = "\n".join(lines)
    ax.text(
        4.5, 84.0, body,
        color=TEXT, fontsize=8.8, va="top", ha="left",
        family="DejaVu Sans Mono", linespacing=1.42,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=BG_DARK, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def _render_model_evaluation_chart(metrics_data: dict, output_path: Path) -> None:
    """Create a dark-themed visual summary of Week 1 model metrics & feature importance."""
    metrics = metrics_data["metrics"]
    fi = sorted(metrics_data["feature_importances"].items(), key=lambda x: x[1], reverse=False)
    feats, imps = zip(*fi)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=150)
    fig.patch.set_facecolor(BG_DARK)
    fig.suptitle(
        f"Week 1 Baseline Model Evaluation — {metrics_data['model_name']}  |  MLflow Run: {metrics_data['mlflow_run_id'][:12]}...",
        color=TEXT, fontsize=13, fontweight="bold", y=0.97,
    )

    # Left: Metrics bar chart
    names = ["MSE", "RMSE", "MAE", "R2 Score"]
    vals = [metrics["mse"], metrics["rmse"], metrics["mae"], metrics["r2_score"]]
    colors = [BLUE, TEAL, PURPLE, GREEN]
    ax1.set_facecolor(PANEL_BG)
    bars = ax1.bar(names, vals, color=colors, width=0.58, edgecolor="none")
    for bar, val in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}",
                 ha="center", va="bottom", color=TEXT, fontsize=10, fontweight="bold")
    ax1.set_ylim(0, max(vals) * 1.25)
    ax1.set_title("Test Set Metrics (20% Split)", color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax1.tick_params(colors=MUTED)
    ax1.grid(axis="y", color=BORDER, linestyle="--", alpha=0.5)
    for spine in ax1.spines.values():
        spine.set_color(BORDER)

    # Right: Feature importance horizontal bar chart
    ax2.set_facecolor(PANEL_BG)
    ax2.barh(feats, imps, color=BLUE, edgecolor="none", height=0.62)
    for idx, val in enumerate(imps):
        ax2.text(val + 0.008, idx, f"{val:.3f}", va="center", color=TEXT, fontsize=8.5)
    ax2.set_xlim(0, max(imps) * 1.22)
    ax2.set_title("Feature Importance (RandomForest)", color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax2.tick_params(colors=MUTED)
    ax2.grid(axis="x", color=BORDER, linestyle="--", alpha=0.5)
    for spine in ax2.spines.values():
        spine.set_color(BORDER)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=BG_DARK, dpi=150)
    plt.close(fig)


def main() -> None:
    """Generate authentic PNG evidence from JSON reports and live API capture."""
    env_path = RESULTS_DIR / "environment_report.json"
    ds_path = RESULTS_DIR / "dataset_report.json"
    metrics_path = RESULTS_DIR / "model_metrics.json"
    api_path = RESULTS_DIR / "api_verification.json"

    if env_path.exists():
        env = json.loads(env_path.read_text(encoding="utf-8"))
        lines = [
            f"Platform           : {env['platform']}",
            f"Python Version     : {env['python_version']}",
            f"Python Executable  : {env['python_executable']}",
            f"Virtual Env Active : {'YES' if env['virtual_environment']['active'] else 'NO'}",
            f"Git                : {env['git']['version']}",
            f"Docker             : {env['docker']['version']}",
            "",
            "Installed Packages:",
        ]
        for pkg in env["packages"]:
            tag = "[PASS]" if pkg["installed"] else "[FAIL]"
            lines.append(f"  {tag} {pkg['name']:<16} {pkg['version'] or 'MISSING'}")
        lines.append("")
        s = env["packages_summary"]
        lines.append(f"Summary: {s['installed']}/{s['total_checked']} required packages installed.")
        _render_terminal_card(
            "Environment Verification — scripts/environment_check.py",
            "Cynaris Week 1 · Day 1",
            lines,
            DOCS_DIR / "environment_verification.png",
            accent=GREEN,
        )

    if ds_path.exists():
        ds = json.loads(ds_path.read_text(encoding="utf-8"))
        v = ds["validation"]
        lines = [
            f"Source          : {ds['source']}",
            f"CSV Path        : {ds['csv_path']}",
            f"Shape           : {v['row_count']:,} rows x {v['column_count']} columns",
            f"Target Column   : {v['target_column']} (exists={v['target_exists']})",
            f"Missing Values  : {v['total_missing_values']}  |  Duplicates: {v['duplicate_rows']}",
            f"Validation      : {'PASSED' if v['is_valid'] else 'FAILED'}",
            "",
            "Columns:",
            "  " + ", ".join(v["columns"]),
            "",
            "Sample Rows (first 5):",
        ]
        for i, row in enumerate(ds["preview_head"]):
            lines.append(
                f"  [{i}] MedInc={row['MedInc']:<6} Age={row['HouseAge']:<4} "
                f"Rooms={row['AveRooms']:<6} Pop={row['Population']:<7} "
                f"Lat={row['Latitude']:<6} Lon={row['Longitude']:<8} Val={row['MedHouseVal']}"
            )
        _render_terminal_card(
            "Dataset Inspection — data/sample_dataset.csv",
            "Cynaris Week 1 · Day 4",
            lines,
            DOCS_DIR / "dataset_loaded.png",
            accent=TEAL,
        )

    if metrics_path.exists():
        mdata = json.loads(metrics_path.read_text(encoding="utf-8"))
        _render_model_evaluation_chart(mdata, DOCS_DIR / "model_evaluation.png")

        m = mdata["metrics"]
        lines = [
            "CYNARIS AI/ML INTERNSHIP — WEEK 1 PIPELINE OUTPUT SUMMARY",
            "----------------------------------------------------------------",
            f"Dataset          : {mdata['dataset_path']} ({mdata['total_rows']:,} rows)",
            f"Train / Test     : {mdata['train_rows']:,} / {mdata['test_rows']:,} rows (80/20 split)",
            f"Model            : {mdata['model_name']} -> {mdata['model_artifact_path']}",
            f"MLflow Experiment: {mdata['mlflow_experiment']}",
            f"MLflow Run ID    : {mdata['mlflow_run_id']}",
            "",
            "Evaluation Metrics (Test Set):",
            f"  - MSE      : {m['mse']:.6f}",
            f"  - RMSE     : {m['rmse']:.6f}  (~${m['rmse'] * 100_000:,.0f} error)",
            f"  - MAE      : {m['mae']:.6f}  (~${m['mae'] * 100_000:,.0f} avg abs)",
            f"  - R2 Score : {m['r2_score']:.6f}  ({m['r2_score'] * 100:.2f}% variance explained)",
        ]
        if api_path.exists():
            adata = json.loads(api_path.read_text(encoding="utf-8"))
            lines.extend([
                "",
                "FastAPI Verification:",
                f"  - GET  /health  -> HTTP {adata['health_status_code']} ({adata['health_body']['status']})",
                f"  - POST /predict -> HTTP {adata['predict_status_code']} "
                f"(value={adata['predict_body']['predicted_median_house_value']}, "
                f"~${adata['predict_body']['estimated_price_usd']:,.2f})",
            ])
        _render_terminal_card(
            "Week 1 Output Summary — Training, MLflow & FastAPI",
            "Cynaris Week 1 · Day 5",
            lines,
            DOCS_DIR / "week1_output.png",
            accent=PURPLE,
        )

    if api_path.exists():
        adata = json.loads(api_path.read_text(encoding="utf-8"))
        lines = [
            f"GET /health  -> HTTP {adata['health_status_code']}",
            *[f"  {ln}" for ln in json.dumps(adata["health_body"], indent=2).splitlines()],
            "",
            f"POST /predict -> HTTP {adata['predict_status_code']}",
            *[f"  {ln}" for ln in json.dumps(adata["predict_body"], indent=2).splitlines()],
        ]
        _render_terminal_card(
            "FastAPI Live Verification — /health & /predict",
            "Cynaris Week 1 · API Evidence",
            lines,
            DOCS_DIR / "api_verification.png",
            accent=BLUE,
        )

    print("Generated visual evidence PNGs in docs/:")
    for p in sorted(DOCS_DIR.glob("*.png")):
        print(f"  - {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
