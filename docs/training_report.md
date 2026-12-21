# Week 1 Baseline Model Training Report

**Project:** MLOps Capstone: Full Production Pipeline  
**Organization:** Cynaris Solutions Private Limited  
**Generated (UTC):** 2026-12-21T08:53:44.705986+00:00  
**MLflow Experiment:** `MLOps-Baseline-Experiment`  
**MLflow Run ID:** `0ae18ccc67d04d209176c83ee68691ea`

## 1. Dataset Summary

| Property | Value |
| --- | --- |
| Dataset | California Housing (`sklearn.datasets.fetch_california_housing`) |
| CSV Path | `data/sample_dataset.csv` |
| Total Rows (after cleaning) | 20640 |
| Training Rows | 16512 |
| Testing Rows | 4128 |
| Feature Count | 8 |
| Target Column | `MedHouseVal` |

## 2. Model & Hyperparameters

- **Algorithm:** `RandomForestRegressor`
- **Artifact Path:** `models/baseline_model.joblib`

| Parameter | Value |
| --- | --- |
| `n_estimators` | `100` |
| `max_depth` | `12` |
| `min_samples_split` | `4` |
| `min_samples_leaf` | `2` |
| `random_state` | `42` |
| `n_jobs` | `-1` |

## 3. Evaluation Metrics (Test Set)

| Metric | Value | Interpretation |
| --- | --- | --- |
| **MSE** (Mean Squared Error) | `0.271488` | Average squared error in ($100k)^2 units |
| **RMSE** (Root Mean Squared Error) | `0.521045` | Average prediction error (~$52,104) |
| **MAE** (Mean Absolute Error) | `0.343795` | Median-like average absolute error (~$34,380) |
| **R2 Score** | `0.792822` | Explains **79.28%** of variance in house values |

## 4. Feature Importance

| Feature | Importance |
| --- | --- |
| `MedInc` | 0.5649 |
| `AveOccup` | 0.1389 |
| `Longitude` | 0.0839 |
| `Latitude` | 0.0838 |
| `HouseAge` | 0.0501 |
| `AveRooms` | 0.0364 |
| `Population` | 0.0215 |
| `AveBedrms` | 0.0205 |

## 5. MLflow Tracking Details

- **Tracking URI:** `sqlite:///C:/Users/kurru/.gemini/antigravity/scratch/ai-ml-internship/mlflow.db`
- **Experiment Name:** `MLOps-Baseline-Experiment`
- **Run ID:** `0ae18ccc67d04d209176c83ee68691ea`
- **Logged Artifacts:** Trained scikit-learn model (`model`), saved metrics, and parameters.

## 6. Next Steps (Weeks 2–12)

1. Compare additional algorithms (GradientBoostingRegressor, XGBoost, Ridge).
2. Add cross-validation and hyperparameter tuning.
3. Track dataset versions with DVC and promote winning models in the MLflow Model Registry.
