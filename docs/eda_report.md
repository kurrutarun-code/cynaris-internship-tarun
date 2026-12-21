# Week 1 Day 4 — Exploratory Data Analysis (EDA) Report

**Dataset:** California Housing (`data/sample_dataset.csv`)  
**Rows:** 20,640  
**Columns:** 9  
**Duplicates:** 0  
**Total Missing Values:** 0

## 1. Column Types & Missing Values

| Column | Data Type | Missing Values |
| --- | --- | --- |
| `MedInc` | `float64` | 0 |
| `HouseAge` | `float64` | 0 |
| `AveRooms` | `float64` | 0 |
| `AveBedrms` | `float64` | 0 |
| `Population` | `float64` | 0 |
| `AveOccup` | `float64` | 0 |
| `Latitude` | `float64` | 0 |
| `Longitude` | `float64` | 0 |
| `MedHouseVal` | `float64` | 0 |

## 2. Correlation with Target (`MedHouseVal`)

| Feature | Pearson Correlation |
| --- | --- |
| `MedHouseVal` | `1.0000` |
| `MedInc` | `0.6881` |
| `AveRooms` | `0.1519` |
| `HouseAge` | `0.1056` |
| `AveOccup` | `-0.0237` |
| `Population` | `-0.0246` |
| `Longitude` | `-0.0460` |
| `AveBedrms` | `-0.0467` |
| `Latitude` | `-0.1442` |

## 3. Statistical Summary

```text
          MedInc   HouseAge   AveRooms  AveBedrms  Population   AveOccup   Latitude  Longitude  MedHouseVal
count  20640.000  20640.000  20640.000  20640.000   20640.000  20640.000  20640.000  20640.000    20640.000
mean       3.871     28.639      5.429      1.097    1425.477      3.071     35.632   -119.570        2.069
std        1.900     12.586      2.474      0.474    1132.462     10.386      2.136      2.004        1.154
min        0.500      1.000      0.846      0.333       3.000      0.692     32.540   -124.350        0.150
25%        2.563     18.000      4.441      1.006     787.000      2.430     33.930   -121.800        1.196
50%        3.535     29.000      5.229      1.049    1166.000      2.818     34.260   -118.490        1.797
75%        4.743     37.000      6.052      1.100    1725.000      3.282     37.710   -118.010        2.647
max       15.000     52.000    141.909     34.067   35682.000   1243.333     41.950   -114.310        5.000
```

## 4. Generated Visualizations

- `results/figures/feature_distributions.png`
- `results/figures/target_distribution.png`
- `results/figures/correlation_heatmap.png`
- `results/figures/income_vs_value.png`
