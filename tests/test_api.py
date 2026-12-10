"""Tests of the FastAPI service."""
from fastapi.testclient import TestClient

from app.api import app
from tests.conftest import make_raw_customers


def test_health_endpoint():
    """The service answers the liveness check."""
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_predict_endpoint_scores_customers(trained_model):
    """Valid customers are scored and returned sorted by risk."""
    assert trained_model
    customers = make_raw_customers(rows=5, seed=9).to_dict(orient="records")
    with TestClient(app) as client:
        response = client.post("/predict", json={"customers": customers})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == 5
    assert predictions[0]["churn_probability"] >= predictions[-1]["churn_probability"]


def test_predict_endpoint_rejects_missing_columns(trained_model):
    """Customers without the required columns get a 422 with an explanation."""
    assert trained_model
    with TestClient(app) as client:
        response = client.post("/predict", json={"customers": [{"gender": "Male"}]})
    assert response.status_code == 422
    assert "Missing required columns" in response.json()["detail"]
