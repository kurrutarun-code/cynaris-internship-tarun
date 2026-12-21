"""Week 1: Pandas fundamentals exercises for data manipulation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "data" / "sample_dataset.csv"
PROCESSED_PATH = PROJECT_ROOT / "results" / "pandas_exercise_output.csv"


def main() -> None:
    """Run all 12 required Pandas exercises using real project data."""
    print("=" * 65)
    print("WEEK 1 — PANDAS FUNDAMENTALS FOR DATA MANIPULATION")
    print("=" * 65)

    # 1. Create a DataFrame from scratch
    demo_df = pd.DataFrame({
        "student": ["Aarav", "Priya", "Rohan", "Ananya"],
        "week": [1, 1, 1, 1],
        "score": [88, 94, np.nan, 91],
    })
    print("\n1. Created Sample DataFrame:")
    print(demo_df.to_string(index=False))

    # 2. Read a real CSV file
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"{CSV_PATH} not found. Run `python scripts/load_data.py` first."
        )
    df = pd.read_csv(CSV_PATH)
    print(f"\n2. Loaded CSV: {CSV_PATH.relative_to(PROJECT_ROOT)} ({df.shape[0]} rows, {df.shape[1]} cols)")

    # 3. First five rows
    print("\n3. First 5 Rows:")
    print(df.head(5).to_string())

    # 4. Last five rows
    print("\n4. Last 5 Rows:")
    print(df.tail(5).to_string())

    # 5. Column names and data types
    print("\n5. Columns & Data Types:")
    for col, dtype in df.dtypes.items():
        print(f"   - {col:<12}: {dtype}")

    # 6. Detect missing values
    print("\n6. Missing Values (demo DataFrame & housing dataset):")
    print(f"   Demo missing count    : {int(demo_df['score'].isna().sum())}")
    print(f"   Housing missing count : {int(df.isna().sum().sum())}")

    # 7. Fill missing numeric values with median
    demo_df["score"] = demo_df["score"].fillna(demo_df["score"].median())
    print("\n7. Demo DataFrame after median imputation:")
    print(demo_df.to_string(index=False))

    # 8. Filter rows (higher-income households with newer homes)
    filtered = df[(df["MedInc"] > 6.0) & (df["HouseAge"] <= 20)].copy()
    print(f"\n8. Filtered Rows (MedInc > 6.0 & HouseAge <= 20): {len(filtered)} rows")

    # 9. Feature engineering (new columns)
    filtered["RoomsPerBedroom"] = (
        filtered["AveRooms"] / filtered["AveBedrms"].replace(0, np.nan)
    ).round(2)
    filtered["EstimatedValueUSD"] = (filtered["MedHouseVal"] * 100_000).round(0)
    print("\n9. Created Engineered Features: RoomsPerBedroom, EstimatedValueUSD")

    # 10. Group data by AgeBucket
    filtered["AgeBucket"] = pd.cut(
        filtered["HouseAge"],
        bins=[0, 5, 10, 15, 20],
        labels=["0-5 yrs", "6-10 yrs", "11-15 yrs", "16-20 yrs"],
        include_lowest=True,
    )
    grouped = (
        filtered.groupby("AgeBucket", observed=False)["MedHouseVal"]
        .agg(["count", "mean", "median"])
        .round(3)
    )
    print("\n10. Grouped Summary by House Age Bucket:")
    print(grouped.to_string())

    # 11. Sort results
    top_rows = filtered.sort_values(by="MedHouseVal", ascending=False).head(10)
    print("\n11. Top 5 Sorted Rows by MedHouseVal:")
    print(top_rows[["MedInc", "HouseAge", "AveRooms", "RoomsPerBedroom", "EstimatedValueUSD"]].head(5).to_string(index=False))

    # 12. Save processed data
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    top_rows.to_csv(PROCESSED_PATH, index=False)
    print(f"\n12. Saved processed subset to: {PROCESSED_PATH.relative_to(PROJECT_ROOT)}")
    print("=" * 65)


if __name__ == "__main__":
    main()
