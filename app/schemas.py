"""Pydantic request and response schemas for the California Housing API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HousingFeatures(BaseModel):
    """Input features required by the California Housing regression model."""

    MedInc: float = Field(..., gt=0, description="Median income in block group (tens of thousands USD)")
    HouseAge: float = Field(..., ge=0, le=120, description="Median house age in block group (years)")
    AveRooms: float = Field(..., gt=0, description="Average number of rooms per household")
    AveBedrms: float = Field(..., gt=0, description="Average number of bedrooms per household")
    Population: float = Field(..., ge=0, description="Block group population")
    AveOccup: float = Field(..., gt=0, description="Average number of household members")
    Latitude: float = Field(..., ge=32.0, le=42.5, description="Block group latitude (California range)")
    Longitude: float = Field(..., ge=-125.0, le=-113.5, description="Block group longitude (California range)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.9841,
                "AveBedrms": 1.0238,
                "Population": 322.0,
                "AveOccup": 2.5556,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }
    }


class PredictionResponse(BaseModel):
    """Response payload returned by the /predict endpoint."""

    predicted_median_house_value: float = Field(
        ..., description="Predicted value in units of $100,000 USD"
    )
    estimated_price_usd: float = Field(
        ..., description="Predicted house price converted to USD"
    )
    model_name: str = Field(..., description="Name of the model that produced the prediction")
    model_version: str = Field(..., description="Pipeline version identifier")
    input_features: HousingFeatures


class HealthResponse(BaseModel):
    """Health check status returned by GET /health."""

    status: str
    model_loaded: bool
    model_path: str
    model_name: str
    version: str
    message: str


class RootResponse(BaseModel):
    """Welcome metadata returned by GET /."""

    project: str
    organization: str
    version: str
    docs_url: str
    health_url: str
    predict_url: str
