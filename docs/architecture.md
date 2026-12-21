# System Architecture & Beginner-Friendly MLOps Guide

**Project:** MLOps Capstone: Full Production Pipeline  
**Organization:** Cynaris Solutions Private Limited  
**Week:** 1 (Foundation)

## 1. What is MLOps? (Beginner-Friendly Explanation)

Think of **MLOps** (Machine Learning Operations) as bringing reliable software engineering practices into Machine Learning projects. In a notebook, a model might work once on one laptop. In a production MLOps pipeline, every step is automated, reproducible, tested, versioned, served via an API, and monitored over time.

| Core MLOps Pillar | Simple Analogy | Role in This Project |
| --- | --- | --- |
| **Data Versioning (DVC)** | "Git for datasets" | Tracks dataset changes without stuffing huge files into Git (planned Weeks 4–6; Week 1 CSV committed per assignment). |
| **Experiment Tracking (MLflow)** | "A lab notebook that never forgets" | Logs hyperparameters, metrics (`MSE`, `RMSE`, `MAE`, `R2`), and model files for every training run. |
| **Model Storage & Registry** | "App store for trained models" | Stores `models/baseline_model.joblib` locally now; promotes Staging/Production models later via MLflow Registry. |
| **Model Serving (FastAPI)** | "A waiter taking prediction orders" | Exposes REST endpoints (`GET /health`, `POST /predict`) with Pydantic validation and Swagger UI docs. |
| **Containerisation (Docker)** | "A shipping container for code" | `Dockerfile` and `docker-compose.yml` package Python + dependencies so the API runs identically everywhere. |
| **CI/CD (GitHub Actions)** | "Automated quality inspector" | `.github/workflows/ci.yml` runs syntax checks and `pytest` automatically on every push or pull request. |
| **Monitoring (Evidently AI)** | "Dashboard warning light" | Detects data drift and performance decay after deployment (starter report/roadmap for Weeks 7–9). |

## 2. Overall System Architecture

```text
[Config: configs/config.yaml]
        |
        v
[src/data_loader.py] ---> [data/sample_dataset.csv] ---> [scripts/eda.py]
        |                                                       |
        v                                                       v
[src/preprocessing.py]                                  [results/figures/*.png]
        |
        v
[src/train.py] <---> [src/evaluate.py]
   |         \
   |          \----> [MLflow: sqlite:///mlflow.db (MLOps-Baseline-Experiment)]
   v
[models/baseline_model.joblib] + [results/model_metrics.json]
        |                               |
        v                               v
[app/main.py (FastAPI)]        [dashboard.py (Streamlit)]
   |                                    |
   +--> /health, /predict, /docs        +--> 10-section dark UI
```

## 3. Component Details

### Data Pipeline (`src/data_loader.py`, `src/preprocessing.py`)
- Fetches the real California Housing dataset (`20,640` rows, `8` numeric features, target `MedHouseVal`).
- Caches locally at `data/sample_dataset.csv` so offline reruns are fast and deterministic.
- Validates row count, column presence, numeric types, missing values, duplicates, and infinite values.

### ML Training & Evaluation Pipeline (`src/train.py`, `src/evaluate.py`, `src/model_utils.py`)
- Reads hyperparameters and paths from `configs/config.yaml` (no magic numbers hidden in code).
- Splits data 80/20 with `random_state=42`.
- Trains `RandomForestRegressor` and evaluates `MSE`, `RMSE`, `MAE`, and `R2 Score`.
- Logs all parameters, metrics, tags, and the sklearn model artifact to MLflow.
- Saves local artifact `models/baseline_model.joblib`, JSON summary `results/model_metrics.json`, tabular run log `results/week1_results.csv`, and report `docs/training_report.md`.

### FastAPI Model Serving (`app/main.py`, `app/schemas.py`, `app/model_service.py`)
- Validates all 8 incoming features with Pydantic (`HousingFeatures`).
- Rejects out-of-range or negative values automatically with HTTP `422`.
- Returns real inference results from the loaded `joblib` model along with USD conversion.
- Provides automatic interactive Swagger UI at `/docs`.

### Future Weeks Roadmap (Scaffolded vs. Planned)

| Feature | Week 1 Status | Planned Enhancement |
| --- | --- | --- |
| **MLflow Tracking** | Implemented (`MLOps-Baseline-Experiment`) | Model Registry stages (Weeks 4–6) |
| **FastAPI Serving** | Implemented (`/`, `/health`, `/predict`) | Auth, rate-limiting, batch inference (Weeks 4–6) |
| **GitHub Actions CI** | Starter workflow created (`.github/workflows/ci.yml`) | Automated linting, Docker build, CT (Weeks 7–9) |
| **Docker** | `Dockerfile` & `docker-compose.yml` ready | Verified container image builds & deployment (Weeks 4–9) |
| **DVC** | Architecture documented & `.gitignore` ready | Remote storage & `dvc.yaml` pipeline (Weeks 4–6) |
| **Evidently AI** | Architecture documented & package installed | Automated drift reports & alerting (Weeks 7–9) |
