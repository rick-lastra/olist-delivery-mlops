"""Construcción reproducible de features y división temporal sin fuga de datos."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from olist_ml.data.db import build_engine, query_to_dataframe
from olist_ml.utils.config import get_settings
from olist_ml.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)

TARGET_COL = "is_late"
ID_COL = "order_id"
TIME_COL = "order_purchase_timestamp"

FORBIDDEN_LEAKAGE_COLS = {
    "order_delivered_customer_date",
    "order_delivered_carrier_date",
    "order_approved_at",
    "review_score",
    "review_creation_date",
    "review_answer_timestamp",
}

FEATURE_COLS: list[str] = [
    "estimated_delivery_days",
    "purchase_dow",
    "purchase_month",
    "purchase_hour",
    "is_weekend",
    "n_items",
    "n_sellers",
    "total_price",
    "total_freight",
    "freight_ratio",
    "total_weight_g",
    "weight_per_item",
    "total_volume_cm3",
    "density_g_cm3",
    "same_state",
    "haversine_km",
    "seller_prev_orders",
    "seller_prev_late_rate",
]


def assert_no_leakage(df: pd.DataFrame) -> None:
    """Falla si aparecen columnas post-compra prohibidas."""
    leaked = FORBIDDEN_LEAKAGE_COLS.intersection(df.columns)
    if leaked:
        raise ValueError(f"Posible fuga de datos detectada en columnas: {sorted(leaked)}")


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega features derivadas disponibles estrictamente al momento de compra."""
    assert_no_leakage(df)
    out = df.copy()
    out[TIME_COL] = pd.to_datetime(out[TIME_COL])

    # En PostgreSQL DOW: 0=domingo, 6=sábado
    out["is_weekend"] = out["purchase_dow"].isin([0, 6]).astype(int)

    safe_price = out["total_price"].replace(0, np.nan)
    safe_items = out["n_items"].replace(0, np.nan)
    safe_volume = out["total_volume_cm3"].replace(0, np.nan)

    out["freight_ratio"] = out["total_freight"] / safe_price
    out["weight_per_item"] = out["total_weight_g"] / safe_items
    out["density_g_cm3"] = out["total_weight_g"] / safe_volume

    return out


def temporal_split(
    df: pd.DataFrame,
    val_start: str,
    test_start: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide en train/val/test de forma cronológica estricta."""
    val_ts = pd.Timestamp(val_start)
    test_ts = pd.Timestamp(test_start)
    if not val_ts < test_ts:
        raise ValueError("val_start debe ser estrictamente anterior a test_start")

    timestamps = pd.to_datetime(df[TIME_COL])
    train_df = df.loc[timestamps < val_ts].copy()
    val_df = df.loc[(timestamps >= val_ts) & (timestamps < test_ts)].copy()
    test_df = df.loc[timestamps >= test_ts].copy()

    logger.info(
        "Split temporal -> train=%d (%.2f%% late), val=%d (%.2f%% late), test=%d (%.2f%% late)",
        len(train_df),
        100 * train_df[TARGET_COL].mean() if len(train_df) else 0.0,
        len(val_df),
        100 * val_df[TARGET_COL].mean() if len(val_df) else 0.0,
        len(test_df),
        100 * test_df[TARGET_COL].mean() if len(test_df) else 0.0,
    )
    return train_df, val_df, test_df


def build_and_save_dataset(
    output_dir: Path = Path("data/processed"),
    sql_path: Path | None = None,
) -> Path:
    """Extrae desde PostgreSQL, genera features y guarda delivery_features.csv."""
    settings = get_settings()
    engine = build_engine(settings.database_url)
    query_file = sql_path or (settings.sql_dir / "03_select_delivery_dataset.sql")
    query = query_file.read_text(encoding="utf-8")

    raw_df = query_to_dataframe(engine, query)
    features_df = add_derived_features(raw_df)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "delivery_features.csv"
    features_df.to_csv(output_path, index=False)

    logger.info(
        "Guardado %s (%d filas, %d columnas, tasa is_late=%.4f)",
        output_path,
        len(features_df),
        features_df.shape[1],
        features_df[TARGET_COL].mean(),
    )
    return output_path


def main() -> None:
    """Punto de entrada CLI para generar el dataset reproducible de features."""
    settings = get_settings()
    configure_logging(settings.log_level)
    build_and_save_dataset()


if __name__ == "__main__":
    main()
