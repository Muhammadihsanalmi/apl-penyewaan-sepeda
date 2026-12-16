"""Smoke and validation tests for Bike Sharing Demand Predictor API."""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_overview() -> None:
    resp = client.get("/api/overview")
    assert resp.status_code == 200
    data = resp.json()
    assert data["dataset"]["rows"] == 17379
    assert data["dataset"]["features"] == 14
    assert data["best_model"] == "HistGradient Boosting"
    assert len(data["models"]) == 4


def test_predict_valid() -> None:
    resp = client.post(
        "/api/predict",
        json={
            "date": "2012-06-15",
            "hr": 17,
            "weathersit": 1,
            "temp_c": 26.0,
            "atemp_c": 28.0,
            "humidity": 55.0,
            "windspeed_kmh": 14.0,
            "holiday": 0,
            "yr": 1,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_count"] > 0
    assert data["demand_tier"] in {"Rendah", "Sedang", "Tinggi", "Puncak"}
    assert len(data["all_models"]) == 4
    assert len(data["normalized_features"]) == 14


def test_predict_invalid_hour() -> None:
    resp = client.post(
        "/api/predict",
        json={
            "date": "2012-06-15",
            "hr": 25,
            "weathersit": 1,
            "temp_c": 26.0,
            "atemp_c": 28.0,
            "humidity": 55.0,
            "windspeed_kmh": 14.0,
        },
    )
    assert resp.status_code == 422


if __name__ == "__main__":
    test_health()
    test_overview()
    test_predict_valid()
    test_predict_invalid_hour()
    print("All API tests passed.")
