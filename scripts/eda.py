"""Week 1 Day 4: Exploratory Data Analysis (EDA) script for California Housing."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_dataset
from src.model_utils import load_config, resolve_path

# Consistent dark visual styling for reports
DARK_BG = "#0F172A"
CARD_BG = "#1E293B"
TEXT_COLOR = "#E2E8F0"
ACCENT_BLUE = "#38BDF8"
ACCENT_TEAL = "#2DD4BF"
ACCENT_PURPLE = "#A78BFA"


def _apply_dark_theme() -> None:
    plt.rcParams.update({
        "figure.facecolor": DARK_BG,
        "axes.facecolor": CARD_BG,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "text.color": TEXT_COLOR,
        "grid.color": "#334155",
        "grid.alpha": 0.4,
    })


def generate_eda_charts(df, figures_dir: Path, target_col: str) -> list[Path]:
    """Generate and save EDA charts under results/figures/."""
    _apply_dark_theme()
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. Feature distributions grid
    feature_cols = [c for c in df.columns if c != target_col]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("California Housing — Feature Distributions", fontsize=16, fontweight="bold", y=0.98)
    for ax, col in zip(axes.flat, feature_cols):
        sns.histplot(df[col], bins=35, kde=True, color=ACCENT_BLUE, ax=ax, edgecolor="none", alpha=0.75)
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    feat_path = figures_dir / "feature_distributions.png"
    fig.savefig(feat_path, dpi=150)
    plt.close(fig)
    saved_paths.append(feat_path)

    # 2. Target distribution chart
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df[target_col], bins=40, kde=True, color=ACCENT_TEAL, ax=ax, edgecolor="none", alpha=0.8)
    ax.axvline(df[target_col].mean(), color=ACCENT_PURPLE, linestyle="--", linewidth=2, label=f"Mean = {df[target_col].mean():.2f}")
    ax.axvline(df[target_col].median(), color="#F59E0B", linestyle=":", linewidth=2, label=f"Median = {df[target_col].median():.2f}")
    ax.set_title("Target Distribution — MedHouseVal ($100k USD)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Median House Value ($100,000 USD)")
    ax.set_ylabel("Count")
    ax.legend(facecolor=CARD_BG, edgecolor="#334155")
    ax.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    target_path = figures_dir / "target_distribution.png"
    fig.savefig(target_path, dpi=150)
    plt.close(fig)
    saved_paths.append(target_path)

    # 3. Correlation heatmap
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="mako",
        center=0,
        square=True,
        linewidths=0.5,
        linecolor=DARK_BG,
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Feature & Target Correlation Heatmap", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    corr_path = figures_dir / "correlation_heatmap.png"
    fig.savefig(corr_path, dpi=150)
    plt.close(fig)
    saved_paths.append(corr_path)

    # 4. Median Income vs Median House Value scatter
    sample = df.sample(n=min(3000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(
        sample["MedInc"],
        sample[target_col],
        c=sample["HouseAge"],
        cmap="viridis",
        alpha=0.55,
        s=14,
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("HouseAge (years)")
    ax.set_title("MedInc vs. MedHouseVal (colored by HouseAge)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Median Income ($10k USD)")
    ax.set_ylabel("Median House Value ($100k USD)")
    ax.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    scatter_path = figures_dir / "income_vs_value.png"
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)
    saved_paths.append(scatter_path)

    return saved_paths


def write_eda_report(df, report_path: Path, target_col: str) -> None:
    """Write a markdown EDA report to docs/eda_report.md."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    missing_rows = "\n".join(
        f"| `{col}` | `{dtype}` | {int(df[col].isna().sum())} |"
        for col, dtype in df.dtypes.items()
    )
    corr_target = df.corr(numeric_only=True)[target_col].sort_values(ascending=False)
    corr_rows = "\n".join(f"| `{col}` | `{val:.4f}` |" for col, val in corr_target.items())
    stats_md = df.describe().round(3).to_string()

    content = f"""# Week 1 Day 4 — Exploratory Data Analysis (EDA) Report

**Dataset:** California Housing (`data/sample_dataset.csv`)  
**Rows:** {len(df):,}  
**Columns:** {df.shape[1]}  
**Duplicates:** {int(df.duplicated().sum())}  
**Total Missing Values:** {int(df.isna().sum().sum())}

## 1. Column Types & Missing Values

| Column | Data Type | Missing Values |
| --- | --- | --- |
{missing_rows}

## 2. Correlation with Target (`{target_col}`)

| Feature | Pearson Correlation |
| --- | --- |
{corr_rows}

## 3. Statistical Summary

```text
{stats_md}
```

## 4. Generated Visualizations

- `results/figures/feature_distributions.png`
- `results/figures/target_distribution.png`
- `results/figures/correlation_heatmap.png`
- `results/figures/income_vs_value.png`
"""
    report_path.write_text(content, encoding="utf-8")


def main() -> None:
    """Execute full EDA and save statistical report and charts."""
    cfg = load_config()
    df = load_dataset(cfg["data"]["raw_path"], min_rows=cfg["data"]["min_rows"])
    target_col = cfg["data"]["target_column"]
    figures_dir = resolve_path(cfg["results"]["figures_dir"])

    print("=" * 65)
    print("EXPLORATORY DATA ANALYSIS — CALIFORNIA HOUSING")
    print("=" * 65)
    print(f"Dataset Shape      : {df.shape}")
    print(f"Missing Values     : {int(df.isna().sum().sum())}")
    print(f"Duplicate Rows     : {int(df.duplicated().sum())}")
    print("\nStatistical Summary:")
    print(df.describe().round(3).to_string())

    charts = generate_eda_charts(df, figures_dir, target_col)
    report_path = resolve_path("docs/eda_report.md")
    write_eda_report(df, report_path, target_col)

    print("\nGenerated Charts:")
    for chart in charts:
        print(f"  - {chart.relative_to(PROJECT_ROOT)}")
    print(f"\nSaved EDA report to: {report_path.relative_to(PROJECT_ROOT)}")
    print("=" * 65)


if __name__ == "__main__":
    main()
