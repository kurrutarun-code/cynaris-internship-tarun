"""FastAPI application for serving the Cynaris MLOps Capstone Week 1 model."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status

from app.model_service import ModelService
from app.schemas import HealthResponse, HousingFeatures, PredictionResponse, RootResponse
from src.model_utils import load_config

config = load_config()
model_service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained baseline model when the API starts."""
    model_service.load()
    yield


app = FastAPI(
    title=config["api"]["title"],
    description=config["api"]["description"],
    version=config["api"]["version"],
    lifespan=lifespan,
)


@app.get("/", response_model=RootResponse, tags=["General"])
def read_root() -> RootResponse:
    """Return basic service metadata and links to interactive docs."""
    return RootResponse(
        project=config["project"]["title"],
        organization=config["project"]["organization"],
        version=config["api"]["version"],
        docs_url="/docs",
        health_url="/health",
        predict_url="/predict",
    )


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check() -> HealthResponse:
    """Verify API availability and confirm whether the ML model is loaded."""
    if not model_service.is_loaded:
        model_service.load()

    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Model not loaded from {model_service.model_path}. "
                f"Error: {model_service.load_error}"
            ),
        )

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_path=str(config["model"]["artifact_path"]),
        model_name=model_service.model_name,
        version=model_service.version,
        message="FastAPI service and baseline model are ready for inference.",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_house_value(features: HousingFeatures) -> PredictionResponse:
    """Predict median California house value from eight housing features."""
    try:
        predicted_value = model_service.predict(features)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc

    return PredictionResponse(
        predicted_median_house_value=round(predicted_value, 4),
        estimated_price_usd=round(predicted_value * 100_000, 2),
        model_name=model_service.model_name,
        model_version=model_service.version,
        input_features=features,
    )
