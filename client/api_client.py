"""Cliente HTTP de ejemplo para consumir la API de FastAPI."""

import httpx

BASE_URL = "http://localhost:8000"

SAMPLE_ORDER = {
    "estimated_delivery_days": 18.0,
    "purchase_dow": 2,
    "purchase_month": 8,
    "purchase_hour": 14,
    "is_weekend": 0,
    "n_items": 1,
    "n_sellers": 1,
    "total_price": 120.0,
    "total_freight": 24.5,
    "freight_ratio": 0.204,
    "total_weight_g": 800.0,
    "weight_per_item": 800.0,
    "total_volume_cm3": 3200.0,
    "density_g_cm3": 0.25,
    "same_state": 0,
    "haversine_km": 650.0,
    "seller_prev_orders": 12,
    "seller_prev_late_rate": 0.08,
}


def main() -> None:
    with httpx.Client(base_url=BASE_URL, timeout=10.0) as client:
        health = client.get("/health")
        health.raise_for_status()
        print("HEALTH:", health.json())

        info = client.get("/v1/model/info")
        info.raise_for_status()
        print("MODEL INFO:", info.json())

        pred = client.post("/v1/predict", json=SAMPLE_ORDER)
        pred.raise_for_status()
        print("PREDICT:", pred.json())


if __name__ == "__main__":
    main()