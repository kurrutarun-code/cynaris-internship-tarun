# Week 2 Day 3 — Feature Engineering Report

**Source Dataset:** `data/cleaned_dataset.csv`  
**Output Dataset:** `data/engineered_dataset.csv` (`20,640 rows x 14 columns`)  
**Target Leakage Check:** Passed (`MedHouseVal` was never referenced when building features).

## 1. Engineered Features

| Feature | Formula | Why It Helps Prediction |
| --- | --- | --- |
| `BedroomsPerRoom` | `AveBedrms / AveRooms (0 if AveRooms == 0)` | Measures the fraction of rooms used as bedrooms. Lower ratios typically indicate larger living/dining areas associated with higher home values. |
| `RoomsPerPerson` | `AveRooms / AveOccup (0 if AveOccup == 0)` | Approximates living space per resident. Wealthier, less crowded neighborhoods generally have more rooms per person than densely occupied areas. |
| `EstimatedHouseholds` | `Population / AveOccup (0 if AveOccup == 0)` | Estimates the number of households inside the block group, separating large residential communities from small high-value enclaves. |
| `LogPopulation` | `log1p(clip(Population, min=0))` | Population is heavily right-skewed (max 35,682 vs. median 1,166). A log1p transform compresses extreme tails for linear and neural models. |
| `LogAveOccup` | `log1p(clip(AveOccup, min=0))` | AveOccup contains extreme outliers (max 1,243.33 vs. median 2.82). A log1p transform stabilizes variance and improves correlation linearity. |

## 2. Skewness & Target Correlation Comparison

| Feature | Group | Skewness | Correlation with `MedHouseVal` |
| --- | --- | --- | --- |
| `MedInc` | Original | `1.647` | `+0.6881` |
| `BedroomsPerRoom` | Engineered | `2.247` | `-0.2556` |
| `LogAveOccup` | Engineered | `3.880` | `-0.2470` |
| `RoomsPerPerson` | Engineered | `17.775` | `+0.2095` |
| `AveRooms` | Original | `20.698` | `+0.1519` |
| `Latitude` | Original | `0.466` | `-0.1442` |
| `HouseAge` | Original | `0.060` | `+0.1056` |
| `EstimatedHouseholds` | Engineered | `3.410` | `+0.0658` |
| `AveBedrms` | Original | `31.317` | `-0.0467` |
| `Longitude` | Original | `-0.298` | `-0.0460` |
| `Population` | Original | `4.936` | `-0.0246` |
| `AveOccup` | Original | `97.640` | `-0.0237` |
| `LogPopulation` | Engineered | `-1.044` | `-0.0212` |

## 3. Saved Plots
- `docs/week2/feature_engineering_distributions.png`
- `docs/week2/feature_engineering_correlations.png`
