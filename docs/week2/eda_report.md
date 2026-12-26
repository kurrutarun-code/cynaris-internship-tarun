# Week 2 Day 1 — Exploratory Data Analysis Report

**Dataset:** `data/sample_dataset.csv` (California Housing)  
**Shape:** `20,640 rows x 9 columns`  
**Target Column:** `MedHouseVal`  
**Missing Values:** `0` (Columns >5% missing: `[]`)  
**Exact Duplicates:** `0`

## Top 3 Feature Correlations with `MedHouseVal`

| Rank | Feature | Pearson Correlation |
| --- | --- | --- |
| 1 | `MedInc` | `+0.6881` |
| 2 | `AveRooms` | `+0.1519` |
| 3 | `Latitude` | `-0.1442` |

## IQR Outlier Summary

| Feature | Outlier Count | Outlier % |
| --- | --- | --- |
| `AveBedrms` | 1,424 | 6.90% |
| `Population` | 1,196 | 5.79% |
| `MedHouseVal` | 1,071 | 5.19% |
| `AveOccup` | 711 | 3.44% |
| `MedInc` | 681 | 3.30% |
| `AveRooms` | 511 | 2.48% |
| `HouseAge` | 0 | 0.00% |
| `Latitude` | 0 | 0.00% |
| `Longitude` | 0 | 0.00% |

## Saved Figures
- `docs/week2/eda_distributions.png`
- `docs/week2/eda_target_distribution.png`
- `docs/week2/correlation_heatmap.png`
