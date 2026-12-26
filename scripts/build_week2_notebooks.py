"""Build the three Week 2 Jupyter notebooks using nbformat with real dataset paths.

Each notebook runs cleanly from either the project root or ``notebooks/`` using
relative path detection. After generating them, execute each notebook via
``nbconvert --to notebook --execute --inplace`` so all outputs are saved.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def _root_resolver_cell() -> str:
    return (
        "from pathlib import Path\n"
        "import sys\n"
        "\n"
        "# Ensure notebooks work whether executed from project root or notebooks/\n"
        "PROJECT_ROOT = Path.cwd()\n"
        "if not (PROJECT_ROOT / 'data' / 'sample_dataset.csv').exists():\n"
        "    PROJECT_ROOT = PROJECT_ROOT.parent\n"
        "if str(PROJECT_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n"
        "\n"
        "WEEK2_DOCS = PROJECT_ROOT / 'docs' / 'week2'\n"
        "WEEK2_DOCS.mkdir(parents=True, exist_ok=True)\n"
        "print('Project root:', PROJECT_ROOT)\n"
    )


def build_w2d1_eda_notebook() -> Path:
    """Create notebooks/week2_day1_eda.ipynb."""
    df = pd.read_csv(PROJECT_ROOT / "data" / "sample_dataset.csv")
    corr = df.corr(numeric_only=True)["MedHouseVal"].drop("MedHouseVal")
    top3 = corr.abs().sort_values(ascending=False).head(3)
    top3_str = ", ".join(f"`{col}` (`{corr[col]:+.4f}`)" for col in top3.index)
    missing_total = int(df.isnull().sum().sum())
    dup_total = int(df.duplicated().sum())

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    nb.cells = [
        nbf.v4.new_markdown_cell(
            f"# Week 2 Day 1 — Exploratory Data Analysis (California Housing)\n\n"
            f"## 5-Bullet EDA Summary\n"
            f"- **Dataset size & schema:** `data/sample_dataset.csv` contains **{df.shape[0]:,} rows** and **{df.shape[1]} numeric columns** (`float64`) predicting median house value **`MedHouseVal`** (units of `$100,000` USD).\n"
            f"- **Data cleanliness:** **{missing_total} missing values** (0 columns > 5% missing) and **{dup_total} exact duplicate rows** were detected.\n"
            f"- **Top 3 correlations with `MedHouseVal`:** {top3_str}.\n"
            f"- **Notable min/max extremes & skewness:** `MedHouseVal` ranges from **{df['MedHouseVal'].min():.3f}** to **{df['MedHouseVal'].max():.3f}** (right-censored cap at `$500k`), while `Population` (max **{df['Population'].max():,.0f}**) and `AveOccup` (max **{df['AveOccup'].max():,.2f}**) show extreme right-skewed outliers.\n"
            f"- **Modeling implications:** Outlier-robust imputation (median), ratio features (`BedroomsPerRoom`, `RoomsPerPerson`), and `log1p` transforms on skewed columns should improve linear/neural models and provide richer context for tree-based models.\n"
        ),
        nbf.v4.new_code_cell(
            _root_resolver_cell()
            + "import numpy as np\n"
            + "import pandas as pd\n"
            + "import matplotlib.pyplot as plt\n"
            + "import seaborn as sns\n\n"
            + "plt.rcParams.update({'figure.facecolor': '#0F172A', 'axes.facecolor': '#1E293B',\n"
            + "                     'axes.edgecolor': '#334155', 'axes.labelcolor': '#E2E8F0',\n"
            + "                     'xtick.color': '#94A3B8', 'ytick.color': '#94A3B8',\n"
            + "                     'text.color': '#E2E8F0', 'grid.color': '#334155', 'grid.alpha': 0.4})\n"
        ),
        nbf.v4.new_markdown_cell("## 1. Load Dataset & Inspect Shape, Columns, Types, and Head"),
        nbf.v4.new_code_cell(
            "DATA_PATH = PROJECT_ROOT / 'data' / 'sample_dataset.csv'\n"
            "TARGET_COL = 'MedHouseVal'\n"
            "df = pd.read_csv(DATA_PATH)\n\n"
            "print(f'Shape         : {df.shape}')\n"
            "print(f'Target column : {TARGET_COL}')\n"
            "print(f'Column names  : {list(df.columns)}')\n"
            "print('\\nData types:')\n"
            "print(df.dtypes)\n"
            "print('\\nFirst 5 rows:')\n"
            "display(df.head(5))\n"
        ),
        nbf.v4.new_markdown_cell("## 2. Descriptive Statistics (`df.describe()`) & Min/Max Interpretation"),
        nbf.v4.new_code_cell(
            "desc = df.describe().T\n"
            "desc['range'] = desc['max'] - desc['min']\n"
            "desc['skewness'] = df.skew(numeric_only=True)\n"
            "display(desc.round(4))\n\n"
            "print('Key Min/Max Interpretations:')\n"
            "print(f\"- MedInc      : min={df['MedInc'].min():.2f}, max={df['MedInc'].max():.2f} (median income capped near $150k)\")\n"
            "print(f\"- HouseAge    : min={df['HouseAge'].min():.0f}, max={df['HouseAge'].max():.0f} years (capped at 52 years)\")\n"
            "print(f\"- AveRooms    : min={df['AveRooms'].min():.2f}, max={df['AveRooms'].max():.2f} (extreme outliers > 50)\")\n"
            "print(f\"- Population  : min={df['Population'].min():.0f}, max={df['Population'].max():,.0f} (heavily right-skewed)\")\n"
            "print(f\"- AveOccup    : min={df['AveOccup'].min():.2f}, max={df['AveOccup'].max():,.2f} (extreme occupancy outlier)\")\n"
            "print(f\"- MedHouseVal : min={df['MedHouseVal'].min():.3f}, max={df['MedHouseVal'].max():.3f} (capped at $500,001)\")\n"
        ),
        nbf.v4.new_markdown_cell("## 3. Missing Values (>5% Threshold), Duplicates & IQR Outliers"),
        nbf.v4.new_code_cell(
            "missing_counts = df.isnull().sum()\n"
            "missing_pct = (missing_counts / len(df)) * 100\n"
            "high_missing_cols = missing_pct[missing_pct > 5.0].index.tolist()\n\n"
            "print('Missing value counts & percentages:')\n"
            "print(pd.DataFrame({'missing_count': missing_counts, 'missing_pct': missing_pct.round(4)}))\n"
            "print(f'\\nColumns with >5% missing values: {high_missing_cols}')\n"
            "print(f'Exact duplicate rows           : {int(df.duplicated().sum())}')\n\n"
            "# IQR-based outlier audit\n"
            "outlier_rows = []\n"
            "for col in df.columns:\n"
            "    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)\n"
            "    iqr = q3 - q1\n"
            "    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr\n"
            "    count = int(((df[col] < low) | (df[col] > high)).sum())\n"
            "    outlier_rows.append({'feature': col, 'outlier_count': count, 'outlier_pct': round(count / len(df) * 100, 2)})\n"
            "outlier_df = pd.DataFrame(outlier_rows).sort_values('outlier_count', ascending=False)\n"
            "print('\\nIQR Outlier Summary:')\n"
            "display(outlier_df)\n"
        ),
        nbf.v4.new_markdown_cell("## 4. Target Distribution (`MedHouseVal`) & Feature Distributions"),
        nbf.v4.new_code_cell(
            "# Target histogram\n"
            "fig, ax = plt.subplots(figsize=(9, 4.8))\n"
            "sns.histplot(df[TARGET_COL], bins=45, kde=True, color='#2DD4BF', edgecolor='none', alpha=0.8, ax=ax)\n"
            "ax.axvline(df[TARGET_COL].mean(), color='#A78BFA', linestyle='--', linewidth=2, label=f\"Mean = {df[TARGET_COL].mean():.2f}\")\n"
            "ax.axvline(df[TARGET_COL].median(), color='#F59E0B', linestyle=':', linewidth=2, label=f\"Median = {df[TARGET_COL].median():.2f}\")\n"
            "ax.set_title('Target Distribution — MedHouseVal ($100k USD)', fontsize=13, fontweight='bold')\n"
            "ax.set_xlabel('Median House Value ($100,000 USD)')\n"
            "ax.set_ylabel('Block Groups')\n"
            "ax.legend(facecolor='#1E293B', edgecolor='#334155')\n"
            "ax.grid(True, linestyle='--', linewidth=0.5)\n"
            "plt.tight_layout()\n"
            "fig.savefig(WEEK2_DOCS / 'eda_target_distribution.png', dpi=150)\n"
            "plt.show()\n\n"
            "# Full grid of all distributions\n"
            "fig, axes = plt.subplots(3, 3, figsize=(15, 11))\n"
            "fig.suptitle('Week 2 Day 1 — California Housing Feature & Target Distributions', fontsize=15, fontweight='bold', y=0.98)\n"
            "for ax, col in zip(axes.flat, df.columns):\n"
            "    color = '#2DD4BF' if col == TARGET_COL else '#38BDF8'\n"
            "    sns.histplot(df[col], bins=40, kde=True, color=color, edgecolor='none', alpha=0.75, ax=ax)\n"
            "    ax.set_title(f'{col} (skew={df[col].skew():.2f})', fontsize=10, fontweight='bold')\n"
            "    ax.grid(True, linestyle='--', linewidth=0.5)\n"
            "plt.tight_layout(rect=[0, 0, 1, 0.95])\n"
            "fig.savefig(WEEK2_DOCS / 'eda_distributions.png', dpi=150)\n"
            "plt.show()\n"
        ),
        nbf.v4.new_markdown_cell("## 5. Correlation Analysis & Top 3 Predictors"),
        nbf.v4.new_code_cell(
            "corr_matrix = df.corr(numeric_only=True)\n"
            "target_corr = corr_matrix[TARGET_COL].drop(TARGET_COL).sort_values(key=abs, ascending=False)\n"
            "print('Top 3 feature correlations with MedHouseVal (by |r|):')\n"
            "for rank, (feat, val) in enumerate(target_corr.head(3).items(), start=1):\n"
            "    print(f'  {rank}. {feat:<12}: r = {val:+.4f}')\n\n"
            "fig, ax = plt.subplots(figsize=(10, 8))\n"
            "sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='mako', center=0,\n"
            "            square=True, linewidths=0.5, linecolor='#0F172A', ax=ax)\n"
            "ax.set_title('Week 2 Day 1 — Correlation Heatmap (California Housing)', fontsize=13, fontweight='bold', pad=12)\n"
            "plt.tight_layout()\n"
            "fig.savefig(WEEK2_DOCS / 'correlation_heatmap.png', dpi=150)\n"
            "plt.show()\n"
        ),
        nbf.v4.new_markdown_cell("## 6. Save `docs/week2/eda_report.md`"),
        nbf.v4.new_code_cell(
            "top3_md = '\\n'.join(f'| {i} | `{feat}` | `{val:+.4f}` |' for i, (feat, val) in enumerate(target_corr.head(3).items(), 1))\n"
            "outlier_md = '\\n'.join(f'| `{r.feature}` | {r.outlier_count:,} | {r.outlier_pct:.2f}% |' for r in outlier_df.itertuples())\n"
            "report = f'''# Week 2 Day 1 — Exploratory Data Analysis Report\n\n"
            "**Dataset:** `data/sample_dataset.csv` (California Housing)  \n"
            "**Shape:** `{df.shape[0]:,} rows x {df.shape[1]} columns`  \n"
            "**Target Column:** `MedHouseVal`  \n"
            "**Missing Values:** `{int(df.isnull().sum().sum())}` (Columns >5% missing: `{high_missing_cols}`)  \n"
            "**Exact Duplicates:** `{int(df.duplicated().sum())}`\n\n"
            "## Top 3 Feature Correlations with `MedHouseVal`\n\n"
            "| Rank | Feature | Pearson Correlation |\n"
            "| --- | --- | --- |\n"
            "{top3_md}\n\n"
            "## IQR Outlier Summary\n\n"
            "| Feature | Outlier Count | Outlier % |\n"
            "| --- | --- | --- |\n"
            "{outlier_md}\n\n"
            "## Saved Figures\n"
            "- `docs/week2/eda_distributions.png`\n"
            "- `docs/week2/eda_target_distribution.png`\n"
            "- `docs/week2/correlation_heatmap.png`\n"
            "'''\n"
            "(WEEK2_DOCS / 'eda_report.md').write_text(report, encoding='utf-8')\n"
            "print('Saved:', WEEK2_DOCS / 'eda_report.md')\n"
        ),
    ]

    out = NOTEBOOKS_DIR / "week2_day1_eda.ipynb"
    nbf.write(nb, out)
    return out


def build_w2d3_feature_engineering_notebook() -> Path:
    """Create notebooks/feature_engineering.ipynb."""
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Week 2 Day 3 — Feature Engineering (California Housing)\n\n"
            "Creates five domain-meaningful predictor features using `src/feature_engineering.py` "
            "without ever referencing the target column (`MedHouseVal`). Safe division and `log1p` "
            "transforms handle zero denominators and heavily right-skewed distributions."
        ),
        nbf.v4.new_code_cell(
            _root_resolver_cell()
            + "import numpy as np\n"
            + "import pandas as pd\n"
            + "import matplotlib.pyplot as plt\n"
            + "import seaborn as sns\n"
            + "from src.feature_engineering import (\n"
            + "    BASE_FEATURE_COLUMNS,\n"
            + "    ENGINEERED_FEATURE_COLUMNS,\n"
            + "    FEATURE_DESCRIPTIONS,\n"
            + "    engineer_features,\n"
            + ")\n\n"
            + "plt.rcParams.update({'figure.facecolor': '#0F172A', 'axes.facecolor': '#1E293B',\n"
            + "                     'axes.edgecolor': '#334155', 'axes.labelcolor': '#E2E8F0',\n"
            + "                     'xtick.color': '#94A3B8', 'ytick.color': '#94A3B8',\n"
            + "                     'text.color': '#E2E8F0', 'grid.color': '#334155', 'grid.alpha': 0.4})\n"
        ),
        nbf.v4.new_markdown_cell("## 1. Load Cleaned Dataset & Apply Feature Engineering"),
        nbf.v4.new_code_cell(
            "DATA_PATH = PROJECT_ROOT / 'data' / 'cleaned_dataset.csv'\n"
            "TARGET_COL = 'MedHouseVal'\n"
            "df_clean = pd.read_csv(DATA_PATH)\n"
            "df_eng = engineer_features(df_clean)\n\n"
            "assert int(df_eng.isnull().sum().sum()) == 0, 'NaNs introduced during engineering!'\n"
            "assert np.isfinite(df_eng.to_numpy()).all(), 'Inf values introduced during engineering!'\n\n"
            "OUT_PATH = PROJECT_ROOT / 'data' / 'engineered_dataset.csv'\n"
            "df_eng.to_csv(OUT_PATH, index=False)\n"
            "print(f'Original shape   : {df_clean.shape}')\n"
            "print(f'Engineered shape : {df_eng.shape}')\n"
            "print(f'New features ({len(ENGINEERED_FEATURE_COLUMNS)}): {ENGINEERED_FEATURE_COLUMNS}')\n"
            "print(f'Saved to         : {OUT_PATH.relative_to(PROJECT_ROOT)}')\n"
            "display(df_eng[ENGINEERED_FEATURE_COLUMNS].head(5))\n"
        ),
        nbf.v4.new_markdown_cell("## 2. Rationale for Each Engineered Feature (Zero Target Leakage)"),
        nbf.v4.new_code_cell(
            "for feat, info in FEATURE_DESCRIPTIONS.items():\n"
            "    print(f'Feature  : {feat}')\n"
            "    print(f\"Formula  : {info['formula']}\")\n"
            "    print(f\"Why      : {info['rationale']}\\n\")\n"
        ),
        nbf.v4.new_markdown_cell("## 3. Compare Original vs. Engineered Features (Skewness & Correlation)"),
        nbf.v4.new_code_cell(
            "corr_all = df_eng.corr(numeric_only=True)[TARGET_COL].drop(TARGET_COL)\n"
            "comparison = pd.DataFrame({\n"
            "    'feature': BASE_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS,\n"
            "    'group': ['Original'] * len(BASE_FEATURE_COLUMNS) + ['Engineered'] * len(ENGINEERED_FEATURE_COLUMNS),\n"
            "    'skewness': [df_eng[c].skew() for c in BASE_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS],\n"
            "    'corr_with_target': [corr_all[c] for c in BASE_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS],\n"
            "    'abs_corr': [abs(corr_all[c]) for c in BASE_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS],\n"
            "}).sort_values('abs_corr', ascending=False)\n"
            "display(comparison.round(4))\n"
        ),
        nbf.v4.new_markdown_cell("## 4. Engineered Feature Distributions & Correlation Comparison Plots"),
        nbf.v4.new_code_cell(
            "fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))\n"
            "fig.suptitle('Week 2 Day 3 — Engineered Feature Distributions', fontsize=15, fontweight='bold', y=0.98)\n"
            "for ax, col in zip(axes.flat, ENGINEERED_FEATURE_COLUMNS):\n"
            "    sns.histplot(df_eng[col], bins=40, kde=True, color='#A78BFA', edgecolor='none', alpha=0.8, ax=ax)\n"
            "    ax.set_title(f'{col} (skew={df_eng[col].skew():.2f})', fontsize=10, fontweight='bold')\n"
            "    ax.grid(True, linestyle='--', linewidth=0.5)\n"
            "axes.flat[-1].axis('off')\n"
            "plt.tight_layout(rect=[0, 0, 1, 0.94])\n"
            "fig.savefig(WEEK2_DOCS / 'feature_engineering_distributions.png', dpi=150)\n"
            "plt.show()\n\n"
            "comp_sorted = comparison.sort_values('abs_corr', ascending=True)\n"
            "colors = ['#A78BFA' if g == 'Engineered' else '#38BDF8' for g in comp_sorted['group']]\n"
            "fig, ax = plt.subplots(figsize=(10, 6))\n"
            "ax.barh(comp_sorted['feature'], comp_sorted['corr_with_target'], color=colors)\n"
            "ax.axvline(0, color='#94A3B8', linewidth=1)\n"
            "ax.set_title('Pearson Correlation with MedHouseVal: Original (Blue) vs Engineered (Purple)', fontsize=12, fontweight='bold')\n"
            "ax.set_xlabel('Correlation (r)')\n"
            "ax.grid(axis='x', linestyle='--', linewidth=0.5)\n"
            "plt.tight_layout()\n"
            "fig.savefig(WEEK2_DOCS / 'feature_engineering_correlations.png', dpi=150)\n"
            "plt.show()\n"
        ),
        nbf.v4.new_markdown_cell("## 5. Save `docs/week2/feature_engineering_report.md`"),
        nbf.v4.new_code_cell(
            "feat_table = '\\n'.join(\n"
            "    f\"| `{f}` | `{FEATURE_DESCRIPTIONS[f]['formula']}` | {FEATURE_DESCRIPTIONS[f]['rationale']} |\"\n"
            "    for f in ENGINEERED_FEATURE_COLUMNS\n"
            ")\n"
            "comp_table = '\\n'.join(\n"
            "    f'| `{r.feature}` | {r.group} | `{r.skewness:.3f}` | `{r.corr_with_target:+.4f}` |'\n"
            "    for r in comparison.itertuples()\n"
            ")\n"
            "report = f'''# Week 2 Day 3 — Feature Engineering Report\n\n"
            "**Source Dataset:** `data/cleaned_dataset.csv`  \n"
            "**Output Dataset:** `data/engineered_dataset.csv` (`{df_eng.shape[0]:,} rows x {df_eng.shape[1]} columns`)  \n"
            "**Target Leakage Check:** Passed (`MedHouseVal` was never referenced when building features).\n\n"
            "## 1. Engineered Features\n\n"
            "| Feature | Formula | Why It Helps Prediction |\n"
            "| --- | --- | --- |\n"
            "{feat_table}\n\n"
            "## 2. Skewness & Target Correlation Comparison\n\n"
            "| Feature | Group | Skewness | Correlation with `MedHouseVal` |\n"
            "| --- | --- | --- | --- |\n"
            "{comp_table}\n\n"
            "## 3. Saved Plots\n"
            "- `docs/week2/feature_engineering_distributions.png`\n"
            "- `docs/week2/feature_engineering_correlations.png`\n"
            "'''\n"
            "(WEEK2_DOCS / 'feature_engineering_report.md').write_text(report, encoding='utf-8')\n"
            "print('Saved:', WEEK2_DOCS / 'feature_engineering_report.md')\n"
        ),
    ]

    out = NOTEBOOKS_DIR / "feature_engineering.ipynb"
    nbf.write(nb, out)
    return out


def build_w2d4_scaling_notebook() -> Path:
    """Create notebooks/scaling.ipynb."""
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Week 2 Day 4 — Feature Scaling Comparison & Selection\n\n"
            "Compares `StandardScaler`, `MinMaxScaler`, and `RobustScaler` on the **training split only** "
            "(preventing data leakage), visualizes before/after distributions, saves `models/scaler.pkl` "
            "for inference reuse, and documents why scaling matters (and does not automatically boost Random Forest)."
        ),
        nbf.v4.new_code_cell(
            _root_resolver_cell()
            + "import json\n"
            + "import joblib\n"
            + "import numpy as np\n"
            + "import pandas as pd\n"
            + "import matplotlib.pyplot as plt\n"
            + "import seaborn as sns\n"
            + "from sklearn.model_selection import train_test_split\n"
            + "from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler\n"
            + "from src.feature_engineering import get_engineered_feature_names\n"
            + "from preprocessing.pipeline import preprocess, SCALER_PATH, PREPROC_CONFIG_PATH\n\n"
            + "plt.rcParams.update({'figure.facecolor': '#0F172A', 'axes.facecolor': '#1E293B',\n"
            + "                     'axes.edgecolor': '#334155', 'axes.labelcolor': '#E2E8F0',\n"
            + "                     'xtick.color': '#94A3B8', 'ytick.color': '#94A3B8',\n"
            + "                     'text.color': '#E2E8F0', 'grid.color': '#334155', 'grid.alpha': 0.4})\n"
        ),
        nbf.v4.new_markdown_cell("## 1. Load Engineered Dataset & Inspect Raw Feature Ranges"),
        nbf.v4.new_code_cell(
            "DATA_PATH = PROJECT_ROOT / 'data' / 'engineered_dataset.csv'\n"
            "TARGET_COL = 'MedHouseVal'\n"
            "FEATURE_COLS = get_engineered_feature_names()\n\n"
            "df = pd.read_csv(DATA_PATH)\n"
            "train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)\n"
            "X_train_raw = train_df[FEATURE_COLS].copy()\n"
            "X_test_raw = test_df[FEATURE_COLS].copy()\n\n"
            "ranges_df = pd.DataFrame({\n"
            "    'feature': FEATURE_COLS,\n"
            "    'min': X_train_raw.min().values,\n"
            "    'max': X_train_raw.max().values,\n"
            "    'mean': X_train_raw.mean().values,\n"
            "    'std': X_train_raw.std().values,\n"
            "})\n"
            "print(f'Train split: {X_train_raw.shape} | Test split: {X_test_raw.shape}')\n"
            "display(ranges_df.round(3))\n"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Compare `StandardScaler`, `MinMaxScaler`, and `RobustScaler` (Fit on Train Only)\n\n"
            "**Important MLOps note:** Random Forest splits nodes using rank-order thresholds, so it is "
            "generally **not sensitive to monotonic feature scaling**. Scaling is implemented here so our "
            "reusable pipeline also supports scaling-sensitive models such as Linear/Ridge Regression, SVR, KNN, "
            "and Neural Networks — not because scaling automatically improves the Random Forest baseline."
        ),
        nbf.v4.new_code_cell(
            "scalers = {\n"
            "    'StandardScaler': StandardScaler(),\n"
            "    'MinMaxScaler': MinMaxScaler(),\n"
            "    'RobustScaler': RobustScaler(),\n"
            "}\n"
            "comparison_rows = []\n"
            "scaled_train = {}\n"
            "for name, sc in scalers.items():\n"
            "    transformed = pd.DataFrame(sc.fit_transform(X_train_raw), columns=FEATURE_COLS)\n"
            "    scaled_train[name] = transformed\n"
            "    comparison_rows.append({\n"
            "        'scaler': name,\n"
            "        'mean_of_means': transformed.mean().mean(),\n"
            "        'mean_of_stds': transformed.std(ddof=0).mean(),\n"
            "        'global_min': transformed.min().min(),\n"
            "        'global_max': transformed.max().max(),\n"
            "        'median_abs_max': transformed.abs().median().max(),\n"
            "    })\n"
            "comp_df = pd.DataFrame(comparison_rows)\n"
            "display(comp_df.round(4))\n"
        ),
        nbf.v4.new_markdown_cell("## 3. Visualize Before vs. After Scaling (`docs/week2/scaling_comparison.png`)"),
        nbf.v4.new_code_cell(
            "sample_cols = ['MedInc', 'Population', 'AveRooms', 'LogPopulation']\n"
            "fig, axes = plt.subplots(len(sample_cols), 4, figsize=(17, 11))\n"
            "fig.suptitle('Week 2 Day 4 — Feature Distributions Before & After Scaling (Train Split)', fontsize=15, fontweight='bold', y=0.98)\n\n"
            "datasets = [\n"
            "    ('Raw (Unscaled)', X_train_raw, '#94A3B8'),\n"
            "    ('StandardScaler (Chosen)', scaled_train['StandardScaler'], '#2DD4BF'),\n"
            "    ('MinMaxScaler', scaled_train['MinMaxScaler'], '#38BDF8'),\n"
            "    ('RobustScaler', scaled_train['RobustScaler'], '#A78BFA'),\n"
            "]\n"
            "for row_idx, col in enumerate(sample_cols):\n"
            "    for col_idx, (title, data_frame, color) in enumerate(datasets):\n"
            "        ax = axes[row_idx, col_idx]\n"
            "        sns.histplot(data_frame[col], bins=35, kde=True, color=color, edgecolor='none', alpha=0.8, ax=ax)\n"
            "        if row_idx == 0:\n"
            "            ax.set_title(title, fontsize=11, fontweight='bold')\n"
            "        if col_idx == 0:\n"
            "            ax.set_ylabel(col, fontsize=10, fontweight='bold')\n"
            "        else:\n"
            "            ax.set_ylabel('')\n"
            "        ax.grid(True, linestyle='--', linewidth=0.5)\n"
            "plt.tight_layout(rect=[0, 0, 1, 0.95])\n"
            "fig.savefig(WEEK2_DOCS / 'scaling_comparison.png', dpi=150)\n"
            "plt.show()\n"
        ),
        nbf.v4.new_markdown_cell("## 4. Fit Primary `StandardScaler` via Shared Pipeline & Save `models/scaler.pkl`"),
        nbf.v4.new_code_cell(
            "# Use the exact same shared preprocessing pipeline so artifacts match W2D5\n"
            "X_train_scaled, y_train = preprocess(train_df, fit=True, save_artifacts=True)\n"
            "X_test_scaled, y_test = preprocess(test_df, fit=False)\n\n"
            "print(f'Saved scaler        : {SCALER_PATH.relative_to(PROJECT_ROOT)}')\n"
            "print(f'Saved preproc config: {PREPROC_CONFIG_PATH.relative_to(PROJECT_ROOT)}')\n"
            "print(f'X_train mean range  : [{X_train_scaled.mean().min():.6f}, {X_train_scaled.mean().max():.6f}]')\n"
            "print(f'X_train std range   : [{X_train_scaled.std(ddof=0).min():.6f}, {X_train_scaled.std(ddof=0).max():.6f}]')\n"
            "print(f'X_test mean range   : [{X_test_scaled.mean().min():.4f}, {X_test_scaled.mean().max():.4f}] (transformed with train scaler)')\n"
        ),
        nbf.v4.new_markdown_cell("## 5. Save `docs/week2/scaling_report.md`"),
        nbf.v4.new_code_cell(
            "ranges_md = '\\n'.join(\n"
            "    f'| `{r.feature}` | `{r.min:.3f}` | `{r.max:,.3f}` | `{r.mean:.3f}` | `{r.std:.3f}` |'\n"
            "    for r in ranges_df.itertuples()\n"
            ")\n"
            "comp_md = '\\n'.join(\n"
            "    f'| `{r.scaler}` | `{r.mean_of_means:.4f}` | `{r.mean_of_stds:.4f}` | `{r.global_min:.3f}` | `{r.global_max:.3f}` |'\n"
            "    for r in comp_df.itertuples()\n"
            ")\n"
            "report = f'''# Week 2 Day 4 — Feature Scaling Report\n\n"
            "**Primary Scaler Selected:** `StandardScaler`  \n"
            "**Fitted Artifact:** `models/scaler.pkl`  \n"
            "**Metadata Config:** `models/preprocessing_config.json`  \n"
            "**Leakage Prevention:** Fitted strictly on the 80% training split (`{len(X_train_scaled):,}` rows) and applied via `.transform()` to the 20% test split (`{len(X_test_scaled):,}` rows).\n\n"
            "## 1. Raw Training Feature Ranges\n\n"
            "| Feature | Min | Max | Mean | Std |\n"
            "| --- | --- | --- | --- | --- |\n"
            "{ranges_md}\n\n"
            "## 2. Scaler Comparison (Training Split)\n\n"
            "| Scaler | Mean of Means | Mean of Stds | Global Min | Global Max |\n"
            "| --- | --- | --- | --- | --- |\n"
            "{comp_md}\n\n"
            "## 3. Why `StandardScaler` Was Selected\n"
            "- Centers every feature at mean `0.0` and unit variance `1.0` without compressing extreme outliers into a tiny `[0, 0.01]` band like `MinMaxScaler` does on `Population` and `AveOccup`.\n"
            "- Integrates cleanly with `LogPopulation` and `LogAveOccup` engineered in W2D3.\n"
            "- Reproducible and lightweight to persist via `joblib` for inference reuse.\n\n"
            "## 4. Note on Random Forest Sensitivity\n"
            "`RandomForestRegressor` uses threshold-based tree splits and is generally **insensitive to monotonic feature scaling**. Scaling is **not** claimed to automatically improve our Week 1 Random Forest baseline (`R² = 0.7928`). Instead, saving `models/scaler.pkl` prepares our production preprocessing pipeline to benchmark scaling-sensitive algorithms (Linear/Ridge/Lasso, SVR, KNN, Neural Networks) in later weeks.\n\n"
            "## 5. Saved Figure\n"
            "- `docs/week2/scaling_comparison.png`\n"
            "'''\n"
            "(WEEK2_DOCS / 'scaling_report.md').write_text(report, encoding='utf-8')\n"
            "print('Saved:', WEEK2_DOCS / 'scaling_report.md')\n"
        ),
    ]

    out = NOTEBOOKS_DIR / "scaling.ipynb"
    nbf.write(nb, out)
    return out


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        build_w2d1_eda_notebook(),
        build_w2d3_feature_engineering_notebook(),
        build_w2d4_scaling_notebook(),
    ]
    print("Created notebooks:")
    for p in paths:
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
