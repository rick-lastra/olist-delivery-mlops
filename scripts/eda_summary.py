"""Resumen EDA reproducible sobre data/processed/delivery_features.csv."""

import logging
from pathlib import Path

import pandas as pd

from olist_ml.features.build_features import FEATURE_COLS, TARGET_COL, TIME_COL
from olist_ml.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)


def main() -> None:
    configure_logging("INFO")
    data_path = Path("data/processed/delivery_features.csv")
    if not data_path.is_file():
        raise FileNotFoundError(
            f"No existe {data_path}. Ejecuta primero: python -m olist_ml.features.build_features"
        )

    df = pd.read_csv(data_path, parse_dates=[TIME_COL])
    logger.info("Filas: %d | Columnas: %d", len(df), df.shape[1])
    logger.info(
        "Rango temporal: %s -> %s",
        df[TIME_COL].min(),
        df[TIME_COL].max(),
    )
    logger.info(
        "Desbalance target (%s): positivos=%d (%.2f%%) | negativos=%d (%.2f%%)",
        TARGET_COL,
        int(df[TARGET_COL].sum()),
        100 * df[TARGET_COL].mean(),
        int((1 - df[TARGET_COL]).sum()),
        100 * (1 - df[TARGET_COL]).mean(),
    )

    nulls = df[FEATURE_COLS].isna().sum()
    nulls = nulls[nulls > 0].sort_values(ascending=False)
    logger.info("Nulos por feature:\n%s", nulls.to_string() if not nulls.empty else "Sin nulos")

    monthly = (
        df.assign(month=df[TIME_COL].dt.to_period("M"))
        .groupby("month")[TARGET_COL]
        .agg(n_orders="count", late_rate="mean")
    )
    logger.info("Volumen y tasa de retraso mensual:\n%s", monthly.to_string())


if __name__ == "__main__":
    main()