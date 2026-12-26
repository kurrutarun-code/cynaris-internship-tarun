# Cynaris AI/ML Internship — Week 2 Final Report

**Project Title:** MLOps Capstone: Full Production Pipeline  
**Organization:** Cynaris Solutions Private Limited  
**Date:** December 26, 2026  
**Milestone:** Week 2 — EDA, Cleaning, Feature Engineering, Scaling & Preprocessing Pipeline (`W2D1`–`W2D5`)

---

## Executive Summary

All five Week 2 tasks (`W2D1`–`W2D5`) have been implemented inside the existing `ai-ml-internship` repository without deleting, overwriting, or breaking any Week 1 files or services. Every dataset, notebook, plot, scaler artifact, report, and test uses the real California Housing dataset (`data/sample_dataset.csv`, `20,640` rows) with verified, reproducible outputs.

---

## Task-by-Task Verified Results

| Day | Deliverable(s) | Verified Result |
| --- | --- | --- |
| **W2D1** | `notebooks/week2_day1_eda.ipynb` (`7/7` cells executed), `docs/week2/eda_report.md`, `docs/week2/eda_distributions.png`, `docs/week2/eda_target_distribution.png`, `docs/week2/correlation_heatmap.png` | `20,640 × 9`, `0` missing (`[]` >5%), `0` duplicates. Top 3 correlations: `MedInc` (`+0.6881`), `AveRooms` (`+0.1519`), `Latitude` (`-0.1442`). IQR outliers flagged (`AveBedrms`: `1,424`, `Population`: `1,196`, `MedHouseVal`: `1,071`). |
| **W2D2** | `scripts/clean_dataset.py`, `data/cleaned_dataset.csv`, `docs/week2/missing_data_report.md` | Before/After: `(20640, 9)` → `(20640, 9)`, `0` → `0` missing values, `0` columns dropped (>40% threshold documented), `assert df.isnull().sum().sum() == 0` passed. |
| **W2D3** | `src/feature_engineering.py`, `notebooks/feature_engineering.ipynb` (`6/6` cells executed), `data/engineered_dataset.csv`, `docs/week2/feature_engineering_report.md`, `docs/week2/feature_engineering_distributions.png`, `docs/week2/feature_engineering_correlations.png` | Added 5 target-leakage-free features (`BedroomsPerRoom`, `RoomsPerPerson`, `EstimatedHouseholds`, `LogPopulation`, `LogAveOccup`). `20,640 × 14`, `0` NaN/Inf. Strongest new correlations: `BedroomsPerRoom` (`-0.2556`), `LogAveOccup` (`-0.2470`), `RoomsPerPerson` (`+0.2095`). `AveOccup` skewness reduced from `97.640` → `3.880` via `log1p`. |
| **W2D4** | `notebooks/scaling.ipynb` (`6/6` cells executed), `models/scaler.pkl`, `models/preprocessing_config.json`, `docs/week2/scaling_report.md`, `docs/week2/scaling_comparison.png` | Compared `StandardScaler`, `MinMaxScaler`, and `RobustScaler` on train split (`16,512` rows). Chose `StandardScaler` (mean `0.0000`, std `1.0000`). Explicitly noted Random Forest is generally insensitive to monotonic scaling; scaler supports future linear/SVR/KNN/NN models. |
| **W2D5** | `preprocessing/__init__.py`, `preprocessing/pipeline.py`, `tests/test_preprocessing_pipeline.py` | Callable `preprocess(df, fit=False)` validates schema, imputes with training medians, engineers features, separates `MedHouseVal`, scales with saved `StandardScaler`, prevents leakage, and returns `(X, y)`. Verified shapes: `X_train (16512, 13)`, `X_test (4128, 13)`, `0` missing. |

---

## Automated Verification Summary

- **`python -m pytest tests/ -v`** → **`22 passed, 0 failed`** (`15` Week 1 + `7` Week 2 tests, `14.24s`)
- **`python week1_checklist.py`** → **`25/25 checks passed`**
- **`python scripts/week2_checklist.py`** → **`19/19 checks passed`**
- **FastAPI smoke test:** `/health` HTTP `200`, `/predict` returns `4.3076` (unchanged Week 1 baseline)
- **Streamlit smoke test:** `/_stcore/health` HTTP `200`

---

## Notes

- Existing Week 1 model (`models/baseline_model.joblib`), MLflow tracking (`MLOps-Baseline-Experiment`), FastAPI endpoints, and Streamlit dashboard were preserved intact.
- Changes are left uncommitted/unpushed in the local working tree so you can review and push to `https://github.com/kurrutarun-code/cynaris-internship-tarun`.
