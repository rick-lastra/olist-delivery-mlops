"""Forecasting diario de pedidos con baseline estacional, LightGBM y backtesting."""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error

from olist_ml.features.build_features import TIME_COL
from olist_ml.utils.config import get_settings
from olist_ml.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)

# Feriados nacionales fijos de Brasil (MM-DD) y fechas móviles clave (2016-2018)
BR_FIXED_HOLIDAYS = {
    "01-01",  # Año Nuevo
    "04-21",  # Tiradentes
    "05-01",  # Día del Trabajo
    "09-07",  # Independencia
    "10-12",  # Nossa Senhora Aparecida
    "11-02",  # Finados
    "11-15",  # Proclamación de la República
    "12-25",  # Navidad
}

BR_SPECIAL_DATES = {
    "2016-11-25",  # Black Friday 2016
    "2017-11-24",  # Black Friday 2017
    "2018-11-23",  # Black Friday 2018
    "2017-02-28",  # Carnaval 2017
    "2018-02-13",  # Carnaval 2018
}

FORECAST_FEATURE_COLS = [
    "dow",
    "month",
    "day",
    "is_weekend",
    "is_br_holiday",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "roll_mean_7",
    "roll_mean_28",
    "roll_std_7",
]


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula Symmetric Mean Absolute Percentage Error en porcentaje (0-200)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_t) + np.abs(y_p)
    ratio = np.where(denom == 0, 0.0, 2.0 * np.abs(y_p - y_t) / denom)
    return float(100.0 * np.mean(ratio))


def is_br_holiday(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Devuelve 1 si la fecha corresponde a feriado nacional fijo o fecha pico en Brasil."""
    dt = pd.DatetimeIndex(pd.to_datetime(dates))
    mm_dd = dt.strftime("%m-%d")
    iso = dt.strftime("%Y-%m-%d")
    mask = mm_dd.isin(BR_FIXED_HOLIDAYS) | iso.isin(BR_SPECIAL_DATES)
    return mask.astype(int)


def build_daily_series(df: pd.DataFrame, time_col: str = TIME_COL) -> pd.DataFrame:
    """Agrega pedidos por día en un calendario continuo rellenando días sin ventas con 0."""
    ts = pd.to_datetime(df[time_col]).dt.floor("D")
    daily = ts.value_counts().sort_index().asfreq("D", fill_value=0)
    out = pd.DataFrame({"ds": daily.index, "y": daily.to_numpy(dtype=float)})
    return out.reset_index(drop=True)


def build_time_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Genera features de calendario, feriados y lags/rolling sin fuga de datos."""
    out = daily_df.copy()
    out["ds"] = pd.to_datetime(out["ds"])
    out = out.sort_values("ds").reset_index(drop=True)

    out["dow"] = out["ds"].dt.dayofweek
    out["month"] = out["ds"].dt.month
    out["day"] = out["ds"].dt.day
    out["is_weekend"] = out["dow"].isin([5, 6]).astype(int)
    out["is_br_holiday"] = is_br_holiday(out["ds"])

    shifted = out["y"].shift(1)
    out["lag_1"] = out["y"].shift(1)
    out["lag_7"] = out["y"].shift(7)
    out["lag_14"] = out["y"].shift(14)
    out["lag_28"] = out["y"].shift(28)
    out["roll_mean_7"] = shifted.rolling(7).mean()
    out["roll_mean_28"] = shifted.rolling(28).mean()
    out["roll_std_7"] = shifted.rolling(7).std()
    return out


def _build_regressor(random_seed: int) -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        min_child_samples=15,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=random_seed,
        verbose=-1,
        n_jobs=-1,
    )


def _predict_recursive(
    model: LGBMRegressor,
    history_df: pd.DataFrame,
    horizon: int,
) -> list[dict[str, Any]]:
    """Genera predicciones recursivas para los próximos `horizon` días."""
    work = history_df[["ds", "y"]].copy()
    work["ds"] = pd.to_datetime(work["ds"])
    last_date = work["ds"].max()

    preds: list[dict[str, Any]] = []
    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=step)
        row = pd.DataFrame({"ds": [next_date], "y": [np.nan]})
        work = pd.concat([work, row], ignore_index=True)

        feat_df = build_time_features(work)
        x_next = feat_df.iloc[[-1]][FORECAST_FEATURE_COLS]
        y_hat = float(max(0.0, model.predict(x_next)[0]))

        work.loc[work.index[-1], "y"] = y_hat
        preds.append({"date": next_date.strftime("%Y-%m-%d"), "predicted_orders": round(y_hat, 2)})
    return preds


def rolling_backtest(
    daily_df: pd.DataFrame,
    horizon: int = 14,
    n_splits: int = 4,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Evalúa baseline estacional (7d) vs LightGBM con rolling-origin backtesting."""
    n = len(daily_df)
    total_eval_days = horizon * n_splits
    if n < total_eval_days + 90:
        raise ValueError("Serie diaria demasiado corta para el backtesting configurado.")

    rows: list[dict[str, Any]] = []
    for split_idx in range(n_splits):
        end_test = n - (n_splits - 1 - split_idx) * horizon
        start_test = end_test - horizon
        train_slice = daily_df.iloc[:start_test].copy()
        test_slice = daily_df.iloc[start_test:end_test].copy()
        y_true = test_slice["y"].to_numpy(dtype=float)

        # Baseline estacional ingenuo: repite los últimos 7 días de train
        last_week = train_slice["y"].iloc[-7:].to_numpy(dtype=float)
        naive_pred = np.resize(last_week, horizon)

        # LightGBM recursivo con lags y feriados
        train_feat = build_time_features(train_slice).dropna().reset_index(drop=True)
        model = _build_regressor(random_seed=random_seed)
        model.fit(train_feat[FORECAST_FEATURE_COLS], train_feat["y"])
        lgb_out = _predict_recursive(model, train_slice, horizon=horizon)
        lgb_pred = np.array([item["predicted_orders"] for item in lgb_out], dtype=float)

        rows.append(
            {
                "split": split_idx + 1,
                "train_end": train_slice["ds"].max().strftime("%Y-%m-%d"),
                "test_start": test_slice["ds"].min().strftime("%Y-%m-%d"),
                "test_end": test_slice["ds"].max().strftime("%Y-%m-%d"),
                "naive_7d_mae": round(float(mean_absolute_error(y_true, naive_pred)), 2),
                "naive_7d_smape": round(smape(y_true, naive_pred), 2),
                "lgbm_mae": round(float(mean_absolute_error(y_true, lgb_pred)), 2),
                "lgbm_smape": round(smape(y_true, lgb_pred), 2),
            }
        )

    return pd.DataFrame(rows)


def train_and_save_forecast(
    data_path: Path = Path("data/processed/delivery_features.csv"),
    artifacts_dir: Path = Path("artifacts"),
    report_path: Path = Path("docs/forecast_backtest.csv"),
    horizon: int = 14,
    n_splits: int = 4,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Entrena el modelo de forecasting, guarda backtesting y artefactos para la API."""
    raw_df = pd.read_csv(data_path, usecols=[TIME_COL])
    daily_df = build_daily_series(raw_df)

    # Recorta la cola inicial casi vacía (2016) para estabilizar la serie
    daily_df = daily_df.loc[daily_df["ds"] >= "2017-01-01"].reset_index(drop=True)
    logger.info(
        "Serie diaria lista: %d días (%s -> %s)",
        len(daily_df),
        daily_df["ds"].min().strftime("%Y-%m-%d"),
        daily_df["ds"].max().strftime("%Y-%m-%d"),
    )

    bt_df = rolling_backtest(daily_df, horizon=horizon, n_splits=n_splits, random_seed=random_seed)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    bt_df.to_csv(report_path, index=False)

    logger.info("Backtesting rolling-origin:\n%s", bt_df.to_string(index=False))
    logger.info(
        "Promedio -> naive_7d MAE=%.2f sMAPE=%.2f%% | lgbm MAE=%.2f sMAPE=%.2f%%",
        bt_df["naive_7d_mae"].mean(),
        bt_df["naive_7d_smape"].mean(),
        bt_df["lgbm_mae"].mean(),
        bt_df["lgbm_smape"].mean(),
    )

    # Entrenamiento final con toda la serie disponible
    feat_df = build_time_features(daily_df).dropna().reset_index(drop=True)
    final_model = _build_regressor(random_seed=random_seed)
    final_model.fit(feat_df[FORECAST_FEATURE_COLS], feat_df["y"])

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, artifacts_dir / "forecast_model.joblib")

    tail_history = daily_df.tail(60).copy()
    history_payload = {
        "model_name": "lightgbm_daily_forecast",
        "last_date": daily_df["ds"].max().strftime("%Y-%m-%d"),
        "avg_backtest_mae": round(float(bt_df["lgbm_mae"].mean()), 2),
        "avg_backtest_smape": round(float(bt_df["lgbm_smape"].mean()), 2),
        "history": [
            {"ds": row["ds"].strftime("%Y-%m-%d"), "y": float(row["y"])}
            for _, row in tail_history.iterrows()
        ],
    }
    (artifacts_dir / "forecast_history.json").write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )
    logger.info("Artefactos guardados en %s", artifacts_dir)
    return bt_df


def predict_from_artifacts(
    horizon: int = 14,
    artifacts_dir: Path = Path("artifacts"),
) -> dict[str, Any]:
    """Carga artefactos de forecasting y devuelve el pronóstico para `horizon` días."""
    model_path = artifacts_dir / "forecast_model.joblib"
    history_path = artifacts_dir / "forecast_history.json"
    if not model_path.is_file() or not history_path.is_file():
        raise FileNotFoundError(
            f"Faltan artefactos de forecasting en {artifacts_dir}. "
            "Ejecuta: python -m olist_ml.models.forecast"
        )

    model: LGBMRegressor = joblib.load(model_path)
    meta = json.loads(history_path.read_text(encoding="utf-8"))
    hist_df = pd.DataFrame(meta["history"])
    predictions = _predict_recursive(model, hist_df, horizon=horizon)
    return {
        "model_name": meta["model_name"],
        "last_observed_date": meta["last_date"],
        "horizon_days": horizon,
        "backtest_mae": meta["avg_backtest_mae"],
        "backtest_smape": meta["avg_backtest_smape"],
        "forecast": predictions,
    }


def main() -> None:
    """Punto de entrada CLI para la Fase 7."""
    settings = get_settings()
    configure_logging(settings.log_level)
    train_and_save_forecast(random_seed=settings.random_seed)


if __name__ == "__main__":
    main()
