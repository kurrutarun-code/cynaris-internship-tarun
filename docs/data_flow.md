# MLOps Pipeline Data Flow

**Project:** MLOps Capstone: Full Production Pipeline  
**Organization:** Cynaris Solutions Private Limited  
**Milestone:** Week 1 Day 3 — Mapping End-to-End Data Flow

## End-to-End ASCII Data Flow Diagram

```text
+-------------------------------------------------------------------------+
|                                 INPUT                                   |
|  California Housing Dataset (sklearn.datasets.fetch_california_housing) |
|                    Cached to: data/sample_dataset.csv                   |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                       DATA LOADING & VALIDATION                         |
|                           src/data_loader.py                            |
|  - Checks row count (>= 500)      - Verifies target (MedHouseVal)       |
|  - Detects missing/NaN values     - Detects duplicate & infinite rows   |
|  - Saves report: results/dataset_report.json                            |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                  DATA CLEANING & TRAIN/TEST SPLITTING                   |
|                          src/preprocessing.py                           |
|  - Drops duplicates               - Replaces +/-inf with NaN            |
|  - Median numeric imputation      - Separates features (X) & target (y) |
|  - Reproducible 80/20 split (random_state=42)                           |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                     MODEL TRAINING & EVALUATION                         |
|                     src/train.py & src/evaluate.py                      |
|  - Algorithm: RandomForestRegressor (configured in configs/config.yaml) |
|  - Metrics: MSE, RMSE, MAE, R2 Score                                    |
+---------------------+---------------------------------+-----------------+
                      |                                 |
                      v                                 v
+------------------------------------+  +----------------------------------+
|        MLFLOW TRACKING             |  |         SAVED ARTIFACTS          |
|  Experiment:                       |  |  - models/baseline_model.joblib  |
|    MLOps-Baseline-Experiment       |  |  - results/model_metrics.json    |
|  - Parameters & hyperparameters    |  |  - results/week1_results.csv     |
|  - Evaluation metrics              |  |  - docs/training_report.md       |
|  - Logged sklearn model artifact   |  |  - results/figures/*.png         |
+------------------------------------+  +-----------------+----------------+
                                                          |
                                                          v
+-------------------------------------------------------------------------+
|                       MODEL SERVING & INTERFACE                         |
|       FastAPI (app/main.py)              Streamlit (dashboard.py)       |
|  - GET /       Service info              - 10 interactive dark views    |
|  - GET /health HTTP 200 readiness        - Reads real metrics & CSV     |
|  - POST /predict Real predictions        - Live prediction form         |
+-------------------------------------------------------------------------+
```

## Stage-by-Stage Summary

| Stage | Module / File | Input | Output |
| --- | --- | --- | --- |
| 1. Acquisition | `src/data_loader.py` | Scikit-learn API | `data/sample_dataset.csv` |
| 2. Inspection & EDA | `scripts/load_data.py`, `scripts/eda.py` | Raw CSV | `results/dataset_report.json`, `results/figures/*.png`, `docs/eda_report.md` |
| 3. Cleaning & Split | `src/preprocessing.py` | DataFrame | Cleaned `X_train, X_test, y_train, y_test` |
| 4. Training | `src/train.py` | Train split + YAML config | `models/baseline_model.joblib` + MLflow run |
| 5. Evaluation | `src/evaluate.py` | Model + Test split | `MSE`, `RMSE`, `MAE`, `R2 Score` |
| 6. Serving | `app/main.py`, `app/model_service.py` | HTTP JSON payload | JSON predicted house value |
| 7. Visualization | `dashboard.py` | CSV, JSON, joblib model | Dark-themed interactive MLOps dashboard |
