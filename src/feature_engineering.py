"""Week 2 Day 3: Reusable, leak-free feature engineering for California Housing.

All engineered features are derived strictly from input predictor columns and
never reference the target column (``MedHouseVal``). Division-by-zero cases are
handled safely.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE_FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

ENGINEERED_FEATURE_COLUMNS = [
    "BedroomsPerRoom",
    "RoomsPerPerson",
    "EstimatedHouseholds",
    "LogPopulation",
    "LogAveOccup",
]

FEATURE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "BedroomsPerRoom": {
        "formula": "AveBedrms / AveRooms (0 if AveRooms == 0)",
        "rationale": (
            "Measures the fraction of rooms used as bedrooms. Lower ratios typically "
            "indicate larger living/dining areas associated with higher home values."
        ),
    },
    "RoomsPerPerson": {
        "formula": "AveRooms / AveOccup (0 if AveOccup == 0)",
        "rationale": (
            "Approximates living space per resident. Wealthier, less crowded neighborhoods "
            "generally have more rooms per person than densely occupied areas."
        ),
    },
    "EstimatedHouseholds": {
        "formula": "Population / AveOccup (0 if AveOccup == 0)",
        "rationale": (
            "Estimates the number of households inside the block group, separating "
            "large residential communities from small high-value enclaves."
        ),
    },
    "LogPopulation": {
        "formula": "log1p(clip(Population, min=0))",
        "rationale": (
            "Population is heavily right-skewed (max 35,682 vs. median 1,166). "
            "A log1p transform compresses extreme tails for linear and neural models."
        ),
    },
    "LogAveOccup": {
        "formula": "log1p(clip(AveOccup, min=0))",
        "rationale": (
            "AveOccup contains extreme outliers (max 1,243.33 vs. median 2.82). "
            "A log1p transform stabilizes variance and improves correlation linearity."
        ),
    },
}


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Safely divide two numeric Series, returning NaN when denominator is 0."""
    denom_clean = denominator.replace(0, np.nan)
    ratio = numerator / denom_clean
    return ratio.replace([np.inf, -np.inf], np.nan)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-meaningful housing features without touching the target.

    Preserves all original columns in their original order and appends five
    engineered features:
    - ``BedroomsPerRoom``
    - ``RoomsPerPerson``
    - ``EstimatedHouseholds``
    - ``LogPopulation``
    - ``LogAveOccup``
    """
    required = {"AveRooms", "AveBedrms", "Population", "AveOccup"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Cannot engineer features; missing required columns: {missing}")

    result = df.copy()

    # Ratio features (safe division; fill any 0-denominator result with 0.0)
    result["BedroomsPerRoom"] = _safe_divide(result["AveBedrms"], result["AveRooms"]).fillna(0.0)
    result["RoomsPerPerson"] = _safe_divide(result["AveRooms"], result["AveOccup"]).fillna(0.0)
    result["EstimatedHouseholds"] = _safe_divide(result["Population"], result["AveOccup"]).fillna(0.0)

    # Log1p transforms for heavily right-skewed positive features
    result["LogPopulation"] = np.log1p(result["Population"].clip(lower=0.0))
    result["LogAveOccup"] = np.log1p(result["AveOccup"].clip(lower=0.0))

    return result


def get_engineered_feature_names() -> list[str]:
    """Return the ordered list of all predictor columns after engineering."""
    return [*BASE_FEATURE_COLUMNS, *ENGINEERED_FEATURE_COLUMNS]
