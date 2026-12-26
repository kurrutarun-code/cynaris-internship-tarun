# MLOps Capstone: Full Production Pipeline

**Organization:** Cynaris Solutions Private Limited  
**Program:** AI/ML Internship — 12-Week Capstone (Week 1 Completed)  
**Author:** AI/ML Intern (2nd-Year B.Tech CSE — AI & ML)

> **Three-Sentence Project Summary:**  
> This Week 1 foundation establishes a reproducible, end-to-end MLOps pipeline on the real California Housing dataset (`20,640` rows) with automated validation, EDA, and a trained `RandomForestRegressor` baseline (`R² = 0.7928`, `RMSE = 0.5210`). Every training run is tracked in MLflow (`MLOps-Baseline-Experiment`) using a modern SQLite backend, served through a validated FastAPI REST API (`/health`, `/predict`), and visualized in a dark-themed Streamlit dashboard. Automated `pytest` tests (`15/15` passing), modular configuration (`configs/config.yaml`), starter Docker/CI files, and comprehensive documentation prepare the repository for the remaining 11 weeks of DVC, Model Registry, CI/CD, and Evidently AI monitoring.

---

## 1. Project Overview

### Problem Statement
Training a machine learning model in a single notebook does not scale to production. Without structured data validation, experiment tracking, automated testing, and API serving, models are hard to reproduce, audit, or deploy safely.

### Objectives
- Build a clean, modular Python ML project layout on Windows 10/11 (PowerShell).
- Ingest, validate, and analyze a real regression dataset (`California Housing`).
- Train and evaluate a reproducible baseline model (`RandomForestRegressor`).
- Track parameters, metrics, and model artifacts with **MLflow**.
- Serve real-time predictions via **FastAPI** with Pydantic input validation.
- Provide a dark-themed **Streamlit** operations dashboard connected to real artifacts.
- Verify everything with automated **pytest** tests and prepare for Weeks 2–12.

---

## 2. Technologies Used

| Category | Tools & Verified Versions |
| --- | --- |
| Language & Runtime | Python `3.12.10` (`venv`), Windows 11, PowerShell |
| Data & ML | `numpy 2.5.5`, `pandas 2.3.3`, `scikit-learn 1.10.0`, `joblib 1.6.0` |
| Visualization | `matplotlib 3.11.2`, `seaborn 0.13.2`, `plotly 5.24.1` |
| MLOps & Tracking | `mlflow 3.19.0` (SQLite backend), `dvc 3.67.1`, `evidently 0.7.23`, `docker 7.2.0` |
| Serving & UI | `fastapi 0.168.3`, `uvicorn 0.58.0`, `pydantic 2.14.4`, `streamlit 1.68.0` |
| Testing & CI | `pytest 9.2.0`, `httpx 0.29.0`, GitHub Actions (`.github/workflows/ci.yml`) |
| Tooling | Git `2.53.0.windows.1`, Docker CLI `29.10.1`, `pyyaml 6.0.5` |

---

## 3. Architecture & Data Flow

See detailed documentation:
- [`docs/architecture.md`](docs/architecture.md) — Beginner-friendly MLOps guide and component breakdown.
- [`docs/data_flow.md`](docs/data_flow.md) — End-to-end pipeline ASCII diagram and stage mapping.

```text
data/sample_dataset.csv (20,640 rows)
   -> src/data_loader.py (validate schema, nulls, duplicates)
   -> src/preprocessing.py (clean + 80/20 split, random_state=42)
   -> src/train.py (RandomForestRegressor + MLflow logging)
   -> models/baseline_model.joblib + results/model_metrics.json
   -> app/main.py (FastAPI /health & /predict) + dashboard.py (Streamlit)
```

---

## 4. Folder Structure

```text
ai-ml-internship/
├── app/                         # FastAPI model serving package
│   ├── __init__.py
│   ├── main.py                  # REST endpoints (/, /health, /predict)
│   ├── model_service.py         # Model loading & inference service
│   └── schemas.py               # Pydantic request/response schemas
├── src/                         # Core MLOps pipeline modules
│   ├── __init__.py
│   ├── data_loader.py           # Dataset download, caching, validation
│   ├── preprocessing.py         # Cleaning, feature/target & train/test split
│   ├── train.py                 # Training pipeline + MLflow tracking
│   ├── evaluate.py              # MSE, RMSE, MAE, R2 metrics
│   └── model_utils.py           # Config loader, path & joblib helpers
├── scripts/                     # Executable CLI & learning exercises
│   ├── environment_check.py     # Day 1 environment & package audit
│   ├── python_fundamentals.py   # Day 1 Python exercise + normalize()
│   ├── numpy_fundamentals.py    # 9 NumPy exercises
│   ├── pandas_fundamentals.py   # 12 Pandas exercises
│   ├── project_structure.py     # Day 2 codebase explorer
│   ├── load_data.py             # Day 4 dataset loader CLI
│   ├── eda.py                   # Day 4 EDA charts & report generator
│   ├── generate_evidence.py     # Visual evidence card generator
│   └── week1_checklist.py       # Week 1 deliverable verifier
├── data/                        # Real California Housing CSV & README
├── models/                      # Saved baseline_model.joblib & README
├── configs/config.yaml          # Central pipeline & API configuration
├── results/                     # JSON/CSV reports & EDA figures/
├── tests/                       # Automated pytest suite (15 tests)
├── docs/                        # Reports, architecture docs & PNG evidence
├── .github/workflows/ci.yml     # Starter GitHub Actions CI workflow
├── Dockerfile                   # Container image for FastAPI serving
├── docker-compose.yml           # Compose setup for API + MLflow UI
├── app.py                       # Root FastAPI convenience entry point
├── dashboard.py                 # Dark-themed 10-section Streamlit dashboard
├── week1_checklist.py           # Root wrapper for Week 1 checklist
└── requirements.txt             # Python dependencies
```

---

## 5. Dataset Description

- **Name:** California Housing (`sklearn.datasets.fetch_california_housing`)
- **File:** `data/sample_dataset.csv` (committed as required by Week 1 assignment)
- **Size:** `20,640` rows × `9` columns (`0` missing values, `0` duplicates)
- **Features (8):** `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`
- **Target (1):** `MedHouseVal` (median house value in units of `$100,000` USD)

---

## 6. Setup & Installation (Windows PowerShell)

```powershell
# 1. Navigate to the project folder
cd C:\Users\kurru\.gemini\antigravity\scratch\ai-ml-internship

# 2. Create virtual environment (already created if cloning locally)
python -m venv venv

# 3. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 4. Install dependencies
pip install -r requirements.txt

# 5. Verify environment
python scripts/environment_check.py
```

---

## 7. Running the Pipeline, MLflow, FastAPI & Dashboard

```powershell
# Load & inspect dataset
python scripts/load_data.py

# Run EDA (saves charts to results/figures/ and docs/eda_report.md)
python scripts/eda.py

# Run learning exercises
python scripts/python_fundamentals.py
python scripts/numpy_fundamentals.py
python scripts/pandas_fundamentals.py
python scripts/project_structure.py

# Train baseline model & log to MLflow
python -m src.train

# Launch MLflow UI (open http://127.0.0.1:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# Launch FastAPI model server (open http://127.0.0.1:8000/docs)
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Launch dark-themed Streamlit dashboard (open http://127.0.0.1:8501)
streamlit run dashboard.py

# Run automated tests & Week 1 checklist
python -m pytest tests/ -v
python week1_checklist.py
```

---

## 8. API Endpoints & Prediction Example

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Project metadata and links to `/docs`, `/health`, `/predict` |
| `GET` | `/health` | Returns HTTP `200` when the trained model is loaded and ready |
| `POST` | `/predict` | Validates 8 features via Pydantic and returns real model prediction |
| `GET` | `/docs` | Interactive Swagger UI documentation |

**Sample PowerShell prediction request:**
```powershell
$body = @{
  MedInc     = 8.3252
  HouseAge   = 41.0
  AveRooms   = 6.9841
  AveBedrms  = 1.0238
  Population = 322.0
  AveOccup   = 2.5556
  Latitude   = 37.88
  Longitude  = -122.23
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

**Actual Verified Response (HTTP `200`):**
```json
{
  "predicted_median_house_value": 4.3076,
  "estimated_price_usd": 430762.65,
  "model_name": "RandomForestRegressor",
  "model_version": "1.0.0"
}
```

---

## 9. Baseline Results & MLflow Tracking

| Metric | Value | Notes |
| --- | --- | --- |
| **Algorithm** | `RandomForestRegressor` | `n_estimators=100`, `max_depth=12`, `random_state=42` |
| **Train / Test Split** | `16,512 / 4,128` | `test_size=0.2` |
| **MSE** | `0.271488` | Mean Squared Error |
| **RMSE** | `0.521045` | Approx. `$52,105` error |
| **MAE** | `0.343795` | Approx. `$34,380` avg absolute error |
| **R² Score** | `0.792822` | **79.28%** variance explained |
| **MLflow Experiment** | `MLOps-Baseline-Experiment` | Backend: `sqlite:///mlflow.db` |
| **MLflow Run ID** | `0ae18ccc67d04d209176c83ee68691ea` | Model logged with skops safety |
| **Automated Tests** | `15 passed, 0 failed` | `python -m pytest tests/ -v` |

---

## 10. Visual Evidence

All evidence images are stored in `docs/` and generated directly from real execution reports:
- `docs/environment_verification.png` — Environment check output (`17/17` packages)
- `docs/dataset_loaded.png` — Real California Housing CSV inspection summary
- `docs/model_evaluation.png` — Baseline test metrics & feature importance charts
- `docs/api_verification.png` — Live FastAPI `/health` and `/predict` JSON responses
- `docs/week1_output.png` — Complete Week 1 pipeline summary card
- `results/figures/*.png` — EDA distributions, target histogram, correlation heatmap, scatter plot

*(Note: `docs/*.png` are rendered verification cards from real tool outputs, not manual browser screenshots.)*

---

## 11. Week 1 Milestones & 12-Week Roadmap

- **Weeks 1–3 (Foundation):** Week 1 completed — environment, architecture, California Housing dataset, EDA, `RandomForestRegressor` baseline, MLflow tracking, FastAPI serving, dashboard, tests, Git init.
- **Weeks 4–6 (Core Implementation):** DVC data versioning pipelines, expanded MLflow experiments & Model Registry, automated training/evaluation pipelines, enhanced serving.
- **Weeks 7–9 (Advanced Features & CI/CD):** Expanded GitHub Actions CI/CD, Evidently AI data drift & performance monitoring, integration testing, Docker deployments.
- **Weeks 10–11 (Optimization & Review):** Pipeline optimization, error handling hardening, documentation polish, peer review readiness.
- **Week 12 (Final Demo):** End-to-end live demonstration, final test report, architecture presentation, internship submission.

---

## 12. Week 2 — EDA, Cleaning, Feature Engineering, Scaling & Preprocessing Pipeline

All five Week 2 deliverables (`W2D1`–`W2D5`) have been added without modifying or breaking any Week 1 functionality.

| Day | Key Files | Verified Highlights |
| --- | --- | --- |
| **W2D1** | `notebooks/week2_day1_eda.ipynb`, `docs/week2/eda_report.md`, `docs/week2/eda_distributions.png`, `docs/week2/correlation_heatmap.png` | `20,640 × 9`, `0` missing (`[]` >5%), `0` duplicates. Top 3 correlations: `MedInc` (`+0.6881`), `AveRooms` (`+0.1519`), `Latitude` (`-0.1442`). |
| **W2D2** | `scripts/clean_dataset.py`, `data/cleaned_dataset.csv`, `docs/week2/missing_data_report.md` | Zero missing values before & after; `assert df.isnull().sum().sum() == 0` passed; `>40%` drop threshold documented. |
| **W2D3** | `src/feature_engineering.py`, `notebooks/feature_engineering.ipynb`, `data/engineered_dataset.csv`, `docs/week2/feature_engineering_report.md` | Added 5 leak-free features (`BedroomsPerRoom`, `RoomsPerPerson`, `EstimatedHouseholds`, `LogPopulation`, `LogAveOccup`); `20,640 × 14`. |
| **W2D4** | `notebooks/scaling.ipynb`, `models/scaler.pkl`, `models/preprocessing_config.json`, `docs/week2/scaling_report.md`, `docs/week2/scaling_comparison.png` | Compared `StandardScaler`, `MinMaxScaler`, `RobustScaler` on train split only; chose `StandardScaler`. Notes Random Forest is generally insensitive to monotonic scaling. |
| **W2D5** | `preprocessing/__init__.py`, `preprocessing/pipeline.py`, `tests/test_preprocessing_pipeline.py` | Callable `preprocess(df, fit=False)` returns leak-free scaled `(X, y)`. Verified shapes: `X_train (16512, 13)`, `X_test (4128, 13)`, `0` missing. |

### Run Week 2 Commands (Windows PowerShell)
```powershell
python scripts/clean_dataset.py
python preprocessing/pipeline.py
python -m pytest tests/ -v        # 22 passed (15 Week 1 + 7 Week 2)
python week1_checklist.py         # 25/25 passed
python scripts/week2_checklist.py # 19/19 passed
```

Full summary: [`docs/week2_report.md`](docs/week2_report.md).

---

## 13. Limitations & Conclusion

- DVC pipelines, MLflow Model Registry promotion, Docker image builds, and Evidently drift reports are scaffolded/planned for Weeks 4–9 and are not claimed as fully productionized yet.
- Week 2 changes are left uncommitted locally for review before pushing to `https://github.com/kurrutarun-code/cynaris-internship-tarun`.
- Weeks 1 and 2 together deliver a tested, reproducible MLOps foundation and leak-free preprocessing pipeline ready for mentor review at Cynaris Solutions Private Limited.
