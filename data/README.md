# Data Directory

This folder stores the dataset used for the Cynaris AI/ML Internship Week 1 baseline pipeline.

- **`sample_dataset.csv`**: Real California Housing dataset downloaded via `sklearn.datasets.fetch_california_housing`.
  - Rows: 20,640
  - Features: `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`
  - Target: `MedHouseVal` (median house value in units of `$100,000` USD)

Regenerate or inspect with:
```powershell
python scripts/load_data.py
```
