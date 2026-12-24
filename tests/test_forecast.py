"""Pruebas unitarias para forecasting, sMAPE y ausencia de fuga en lags."""

import numpy as np
import pandas as pd

from olist_ml.models.forecast import build_daily_series, build_time_features, smape


def test_smape_handles_zeros_and_exact_match() -> None:
    assert smape(np.array([0.0, 10.0]), np.array([0.0, 10.0])) == 0.0
    assert smape(np.array([10.0]), np.array([0.0])) == 200.0


def test_build_daily_series_fills_missing_days() -> None:
    df = pd.DataFrame(
        {
            "order_purchase_timestamp": [
                "2018-01-01 10:00:00",
                "2018-01-01 15:00:00",
                "2018-01-03 09:00:00",
            ]
        }
    )
    daily = build_daily_series(df)
    assert len(daily) == 3
    assert daily["y"].tolist() == [2.0, 0.0, 1.0]


def test_build_time_features_lags_without_leakage() -> None:
    daily = pd.DataFrame(
        {
            "ds": pd.date_range("2018-01-01", periods=35, freq="D"),
            "y": np.arange(35, dtype=float),
        }
    )
    feat = build_time_features(daily)
    assert feat.loc[10, "lag_1"] == 9.0
    assert feat.loc[10, "lag_7"] == 3.0
    # roll_mean_7 en índice 10 promedia días 3..9 (no incluye el día 10)
    assert feat.loc[10, "roll_mean_7"] == 6.0
