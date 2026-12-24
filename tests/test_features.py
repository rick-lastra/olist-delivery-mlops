"""Pruebas unitarias para feature engineering, guardas de leakage y split temporal."""

import pandas as pd
import pytest

from olist_ml.features.build_features import (
    FEATURE_COLS,
    add_derived_features,
    assert_no_leakage,
    temporal_split,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4"],
            "order_purchase_timestamp": [
                "2018-01-10 10:00:00",
                "2018-04-15 14:00:00",
                "2018-06-20 09:00:00",
                "2018-08-05 18:00:00",
            ],
            "estimated_delivery_days": [12.0, 15.0, 10.0, 14.0],
            "purchase_dow": [3, 0, 3, 0],
            "purchase_month": [1, 4, 6, 8],
            "purchase_hour": [10, 14, 9, 18],
            "n_items": [1, 2, 1, 0],
            "n_sellers": [1, 1, 1, 1],
            "total_price": [100.0, 200.0, 0.0, 50.0],
            "total_freight": [20.0, 40.0, 15.0, 10.0],
            "total_weight_g": [500.0, 1000.0, 200.0, 300.0],
            "total_volume_cm3": [1000.0, 2000.0, 0.0, 500.0],
            "same_state": [1, 0, 1, 0],
            "haversine_km": [50.0, 600.0, 30.0, 400.0],
            "seller_prev_orders": [0, 1, 2, 3],
            "seller_prev_late_rate": [0.0, 0.0, 0.5, 0.33],
            "is_late": [0, 1, 0, 0],
        }
    )


def test_assert_no_leakage_raises_on_forbidden_column() -> None:
    df = _sample_df().assign(review_score=5)
    with pytest.raises(ValueError, match="fuga de datos"):
        assert_no_leakage(df)


def test_add_derived_features_columns_and_zero_division() -> None:
    out = add_derived_features(_sample_df())
    for col in FEATURE_COLS:
        assert col in out.columns
    assert out["is_weekend"].tolist() == [0, 1, 0, 1]
    assert out.loc[0, "freight_ratio"] == pytest.approx(0.2)
    assert pd.isna(out.loc[2, "freight_ratio"])
    assert pd.isna(out.loc[2, "density_g_cm3"])
    assert pd.isna(out.loc[3, "weight_per_item"])


def test_temporal_split_orders_strictly() -> None:
    df = add_derived_features(_sample_df())
    train, val, test = temporal_split(df, val_start="2018-05-01", test_start="2018-07-01")
    assert train["order_id"].tolist() == ["o1", "o2"]
    assert val["order_id"].tolist() == ["o3"]
    assert test["order_id"].tolist() == ["o4"]


def test_temporal_split_invalid_dates_raises() -> None:
    df = add_derived_features(_sample_df())
    with pytest.raises(ValueError, match="anterior"):
        temporal_split(df, val_start="2018-07-01", test_start="2018-05-01")
