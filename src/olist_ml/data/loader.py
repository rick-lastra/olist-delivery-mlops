"""Carga idempotente de los 9 CSV de Olist hacia el esquema raw de PostgreSQL."""

import logging
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.engine import Engine

from olist_ml.data.db import build_engine, execute_sql_file
from olist_ml.utils.config import get_settings
from olist_ml.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)

CSV_TABLE_MAP: dict[str, str] = {
    "olist_customers_dataset.csv": "customers",
    "olist_geolocation_dataset.csv": "geolocation",
    "olist_orders_dataset.csv": "orders",
    "olist_order_items_dataset.csv": "order_items",
    "olist_order_payments_dataset.csv": "order_payments",
    "olist_order_reviews_dataset.csv": "order_reviews",
    "olist_products_dataset.csv": "products",
    "olist_sellers_dataset.csv": "sellers",
    "product_category_name_translation.csv": "category_translation",
}


def validate_raw_files(raw_dir: Path, file_map: dict[str, str] = CSV_TABLE_MAP) -> list[Path]:
    """Verifica que existan todos los CSV esperados en data/raw."""
    missing = [name for name in file_map if not (raw_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Faltan archivos CSV de Olist en {raw_dir}: {', '.join(missing)}")
    return [raw_dir / name for name in file_map]


def load_csv_to_table(
    engine: Engine,
    csv_path: Path,
    table_name: str,
    schema: str = "raw",
) -> int:
    """Trunca e inserta un CSV usando COPY nativo de Postgres; devuelve filas cargadas."""
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE TABLE {schema}.{table_name}"))
        raw_conn = conn.connection.driver_connection
        copy_sql = f"COPY {schema}.{table_name} FROM STDIN WITH (FORMAT csv, HEADER true)"
        with (
            raw_conn.cursor() as cur,
            csv_path.open("rb") as f,
            cur.copy(copy_sql) as copy,
        ):
            while chunk := f.read(65_536):
                copy.write(chunk)
        row_count = conn.execute(text(f"SELECT COUNT(*) FROM {schema}.{table_name}")).scalar_one()

    logger.info("Cargadas %d filas en %s.%s", row_count, schema, table_name)
    return int(row_count)


def run_ingestion(raw_dir: Path, sql_dir: Path, engine: Engine) -> dict[str, int]:
    """Ejecuta esquema raw, carga los 9 CSV y crea vistas de features."""
    validate_raw_files(raw_dir)
    execute_sql_file(engine, sql_dir / "01_schema_raw.sql")

    counts: dict[str, int] = {}
    for csv_name, table_name in CSV_TABLE_MAP.items():
        counts[table_name] = load_csv_to_table(engine, raw_dir / csv_name, table_name)

    execute_sql_file(engine, sql_dir / "02_views_features.sql")
    logger.info("Ingesta y creación de vistas completadas.")
    return counts


def main() -> None:
    """Punto de entrada CLI para la ingesta de Fase 1."""
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = build_engine(settings.database_url)
    run_ingestion(settings.raw_data_dir, settings.sql_dir, engine)


if __name__ == "__main__":
    main()
