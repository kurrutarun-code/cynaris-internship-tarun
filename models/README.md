# Models Directory

Stores locally persisted model artifacts produced by the training pipeline.

- **`baseline_model.joblib`**: Serialized scikit-learn `RandomForestRegressor` trained in Week 1 and served by FastAPI (`app/main.py`).

Retrain with:
```powershell
python -m src.train
```
