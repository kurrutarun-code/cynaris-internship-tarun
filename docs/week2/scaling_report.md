# Week 2 Day 4 — Feature Scaling Report

**Primary Scaler Selected:** `StandardScaler`  
**Fitted Artifact:** `models/scaler.pkl`  
**Metadata Config:** `models/preprocessing_config.json`  
**Leakage Prevention:** Fitted strictly on the 80% training split (`16,512` rows) and applied via `.transform()` to the 20% test split (`4,128` rows).

## 1. Raw Training Feature Ranges

| Feature | Min | Max | Mean | Std |
| --- | --- | --- | --- | --- |
| `MedInc` | `0.500` | `15.000` | `3.881` | `1.904` |
| `HouseAge` | `1.000` | `52.000` | `28.608` | `12.602` |
| `AveRooms` | `0.889` | `141.909` | `5.435` | `2.387` |
| `AveBedrms` | `0.333` | `25.636` | `1.097` | `0.433` |
| `Population` | `3.000` | `35,682.000` | `1426.453` | `1137.056` |
| `AveOccup` | `0.692` | `1,243.333` | `3.097` | `11.579` |
| `Latitude` | `32.550` | `41.950` | `35.643` | `2.137` |
| `Longitude` | `-124.350` | `-114.310` | `-119.582` | `2.006` |
| `BedroomsPerRoom` | `0.100` | `1.000` | `0.213` | `0.058` |
| `RoomsPerPerson` | `0.003` | `52.033` | `1.981` | `1.126` |
| `EstimatedHouseholds` | `1.000` | `6,082.000` | `499.987` | `380.968` |
| `LogPopulation` | `1.386` | `10.482` | `7.027` | `0.735` |
| `LogAveOccup` | `0.526` | `7.126` | `1.351` | `0.210` |

## 2. Scaler Comparison (Training Split)

| Scaler | Mean of Means | Mean of Stds | Global Min | Global Max |
| --- | --- | --- | --- | --- |
| `StandardScaler` | `0.0000` | `1.0000` | `-7.677` | `107.116` |
| `MinMaxScaler` | `0.2056` | `0.0878` | `0.000` | `1.000` |
| `RobustScaler` | `0.1491` | `2.2265` | `-7.630` | `1457.371` |

## 3. Why `StandardScaler` Was Selected
- Centers every feature at mean `0.0` and unit variance `1.0` without compressing extreme outliers into a tiny `[0, 0.01]` band like `MinMaxScaler` does on `Population` and `AveOccup`.
- Integrates cleanly with `LogPopulation` and `LogAveOccup` engineered in W2D3.
- Reproducible and lightweight to persist via `joblib` for inference reuse.

## 4. Note on Random Forest Sensitivity
`RandomForestRegressor` uses threshold-based tree splits and is generally **insensitive to monotonic feature scaling**. Scaling is **not** claimed to automatically improve our Week 1 Random Forest baseline (`R² = 0.7928`). Instead, saving `models/scaler.pkl` prepares our production preprocessing pipeline to benchmark scaling-sensitive algorithms (Linear/Ridge/Lasso, SVR, KNN, Neural Networks) in later weeks.

## 5. Saved Figure
- `docs/week2/scaling_comparison.png`
