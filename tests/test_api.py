"""Automated tests for the FastAPI model serving endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from app.main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


def test_root_endpoint() -> None:
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert "project" in body
    assert body["health_url"] == "/health"
    assert body["predict_url"] == "/predict"


def test_health_endpoint_returns_200_with_loaded_model() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_predict_endpoint_returns_real_numeric_prediction() -> None:
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert "predicted_median_house_value" in body
    assert "estimated_price_usd" in body
    assert isinstance(body["predicted_median_house_value"], float)
    assert body["predicted_median_house_value"] > 0
    assert body["estimated_price_usd"] == pytest.approx(
        body["predicted_median_house_value"] * 100_000, abs=10.0
    )


def test_predict_endpoint_validates_bad_input() -> None:
    invalid_payload = dict(VALID_PAYLOAD)
    invalid_payload["MedInc"] = -2.5  # invalid negative income
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422
