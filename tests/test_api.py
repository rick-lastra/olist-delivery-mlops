"""Pruebas unitarias para los endpoints y validaciones de la API FastAPI."""

import numpy as np
from fastapi.testclient import TestClient

from olist_ml.api.main import create_app


class FakeModel:
    """Modelo mínimo compatible con predict_proba para pruebas."""

    def predict_proba(self, df) -> np.ndarray:
        n = len(df)
        p_late = np.full(n, 0.72)
        return np.column_stack([1 - p_late, p_late])


SAMPLE_PAYLOAD = {
    "estimated_delivery_days": 15.0,
    "purchase_dow": 3,
    "purchase_month": 7,
    "purchase_hour": 11,
    "is_weekend": 0,
    "n_items": 2,
    "n_sellers": 1,
    "total_price": 200.0,
    "total_freight": 35.0,
    "freight_ratio": 0.175,
    "total_weight_g": 1200.0,
    "weight_per_item": 600.0,
    "total_volume_cm3": 4000.0,
    "density_g_cm3": 0.3,
    "same_state": 0,
    "haversine_km": 480.0,
    "seller_prev_orders": 5,
    "seller_prev_late_rate": 0.2,
}


def test_health_and_model_info() -> None:
    app = create_app(model=FakeModel(), threshold=0.572, load_on_startup=False)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json() == {"status": "ok", "model_loaded": True}

        r_info = client.get("/v1/model/info")
        assert r_info.status_code == 200
        assert r_info.json()["threshold"] == 0.572
        assert r_info.json()["feature_count"] == 18


def test_predict_and_batch() -> None:
    app = create_app(model=FakeModel(), threshold=0.572, load_on_startup=False)
    with TestClient(app) as client:
        r_single = client.post("/v1/predict", json=SAMPLE_PAYLOAD)
        assert r_single.status_code == 200
        body = r_single.json()
        assert body["late_probability"] == 0.72
        assert body["is_late_predicted"] == 1

        r_batch = client.post("/v1/predict/batch", json={"items": [SAMPLE_PAYLOAD, SAMPLE_PAYLOAD]})
        assert r_batch.status_code == 200
        assert r_batch.json()["count"] == 2


def test_predict_without_model_returns_503() -> None:
    app = create_app(model=None, load_on_startup=False)
    with TestClient(app) as client:
        resp = client.post("/v1/predict", json=SAMPLE_PAYLOAD)
        assert resp.status_code == 503
        assert resp.json()["error"] == "model_unavailable"


def test_predict_invalid_payload_returns_422() -> None:
    app = create_app(model=FakeModel(), threshold=0.572, load_on_startup=False)
    bad = {**SAMPLE_PAYLOAD, "purchase_month": 15}
    with TestClient(app) as client:
        resp = client.post("/v1/predict", json=bad)
        assert resp.status_code == 422
        assert resp.json()["error"] == "validation_error"
