# Cynaris AI/ML Internship — Week 1 Final Report

**Project Title:** MLOps Capstone: Full Production Pipeline  
**Organization:** Cynaris Solutions Private Limited  
**Role:** AI/ML Intern (2nd-Year B.Tech CSE — AI & ML)  
**Date:** December 21, 2026  
**Milestone:** Week 1 Foundation (Days 1–5 Complete)

---

## Executive Summary

All Week 1 foundation deliverables have been implemented, executed, tested, and verified on Windows 11 with Python `3.12.10` inside a dedicated virtual environment. The project establishes a reproducible end-to-end baseline pipeline covering real dataset ingestion, exploratory data analysis, `RandomForestRegressor` training, MLflow `3.19.0` experiment tracking (SQLite backend), FastAPI model serving, a dark-themed Streamlit dashboard, automated `pytest` verification (`15/15` passing), and full architecture documentation ready for Weeks 2–12.

---

## Day-by-Day Deliverable Breakdown

### Day 1 — Python for ML & Environment Verification
- Created isolated project folder `ai-ml-internship/` and Python virtual environment `venv/`.
- Installed all `17/17` required ML/MLOps packages (`mlflow`, `fastapi`, `uvicorn`, `scikit-learn`, `docker`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `joblib`, `pytest`, `httpx`, `evidently`, `dvc`, `streamlit`, `pyyaml`, `plotly`).
- Built and ran `scripts/environment_check.py` → saved `results/environment_report.json` and `docs/environment_verification.png`.
- Built and ran `scripts/python_fundamentals.py` (variables, lists/slicing, dictionary iteration, min-max `normalize()`).
- Built and ran `scripts/numpy_fundamentals.py` (array creation, shapes, descriptive stats, boolean masking, matrix ops, transpose, broadcasting, z-score normalization).

### Day 2 — Pandas & Codebase Structure
- Designed modular, production-ready repository layout (`app/`, `src/`, `scripts/`, `data/`, `models/`, `configs/`, `results/`, `tests/`, `docs/`, `.github/workflows/`).
- Built and ran `scripts/project_structure.py` → counted `26` Python files (excluding `venv`/`__pycache__`) and generated `results/project_structure.txt`.
- Built and ran `scripts/pandas_fundamentals.py` covering DataFrame creation, CSV loading, head/tail, dtypes, missing-value detection & median imputation, filtering, feature engineering, grouping, sorting, and CSV export (`results/pandas_exercise_output.csv`).

### Day 3 — Data Flow & System Architecture
- Documented the end-to-end ASCII pipeline diagram and stage-by-stage input/output mapping in `docs/data_flow.md`.
- Created beginner-friendly MLOps system architecture documentation in `docs/architecture.md` covering data versioning (DVC), experiment tracking (MLflow), model storage/registry, FastAPI serving, Docker containerisation, GitHub Actions CI/CD, and Evidently AI monitoring.

### Day 4 — Exploratory Data Analysis & Real Dataset Loading
- Built `src/data_loader.py` and `scripts/load_data.py`.
- Downloaded and cached the real **California Housing** dataset (`sklearn.datasets.fetch_california_housing`) to `data/sample_dataset.csv`:
  - **Shape:** `20,640` rows × `9` columns
  - **Target:** `MedHouseVal`
  - **Quality:** `0` missing values, `0` duplicate rows, `0` infinite values — validation **PASSED**.
- Built and ran `scripts/eda.py` → generated `docs/eda_report.md` and 4 dark-themed charts under `results/figures/`.
- Saved inspection summary `results/dataset_report.json` and rendered evidence card `docs/dataset_loaded.png`.

### Day 5 — Baseline Model, MLflow, FastAPI, Testing & Evidence
- Built `src/preprocessing.py`, `src/evaluate.py`, `src/model_utils.py`, and `src/train.py`.
- Trained `RandomForestRegressor` (`n_estimators=100`, `max_depth=12`, `min_samples_split=4`, `min_samples_leaf=2`, `random_state=42`) on an 80/20 split (`16,512` train / `4,128` test).
- Logged parameters, metrics, tags, and sklearn model artifact (`skops_trusted_types=["sklearn.tree._tree.Tree"]`) to MLflow experiment **`MLOps-Baseline-Experiment`** (Run ID: `0ae18ccc67d04d209176c83ee68691ea`, backend `sqlite:///mlflow.db`).
- Actual Test Set Metrics:
  - **MSE:** `0.271488`
  - **RMSE:** `0.521045` (~$52,105)
  - **MAE:** `0.343795` (~$34,380)
  - **R² Score:** `0.792822` (79.28% variance explained)
- Saved `models/baseline_model.joblib`, `results/model_metrics.json`, `results/week1_results.csv`, and `docs/training_report.md`.
- Implemented FastAPI serving (`app/main.py`, `app/schemas.py`, `app/model_service.py`) and verified live endpoints:
  - `GET /` → HTTP `200`
  - `GET /health` → HTTP `200` (`model_loaded: true`)
  - `POST /predict` → HTTP `200` (`4.3076`, ≈ `$430,762.65 USD` on sample input)
- Built 10-section dark-themed Streamlit dashboard (`dashboard.py`) backed strictly by real project artifacts.
- Passed automated test suite: **`python -m pytest tests/ -v`** → **`15 passed, 0 failed`**.
- Generated authentic execution evidence PNGs under `docs/` (`environment_verification.png`, `dataset_loaded.png`, `model_evaluation.png`, `api_verification.png`, `week1_output.png`).

---

## Limitations & Transparent Status Notes

- **Evidence PNGs:** The images under `docs/*.png` are rendered visual summaries generated directly from actual JSON/execution outputs via `scripts/generate_evidence.py`, **not** manual browser screenshots. You can open FastAPI (`/docs`), MLflow (`:5000`), and Streamlit (`:8501`) locally to capture live browser screenshots if required by your mentor.
- **Port 8000:** During live verification, port `8000` already had an unrelated process listening, so the automated probe verified FastAPI on a free local port (`50989`) without disturbing the existing process.
- **Weeks 2–12 Scaffolded Items:** `Dockerfile`, `docker-compose.yml`, and `.github/workflows/ci.yml` are prepared and ready, and `dvc` / `evidently` are installed, but full DVC pipelines, MLflow Model Registry promotion, Docker image builds, and Evidently drift monitoring are planned for Weeks 4–9.
- **GitHub Remote:** No remote Git URL was configured, so commits are ready locally pending your repository URL.
