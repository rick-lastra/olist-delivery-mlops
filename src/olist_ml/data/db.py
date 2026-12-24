"""Utilidades de conexión a PostgreSQL y ejecución de archivos SQL."""

import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


def build_engine(database_url: str) -> Engine:
    """Crea un engine de SQLAlchemy con verificación de conexión."""
    return create_engine(database_url, pool_pre_ping=True)


def execute_sql_file(engine: Engine, sql_path: Path) -> None:
    """Ejecuta un archivo SQL completo dentro de una transacción."""
    if not sql_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo SQL: {sql_path}")
    sql_content = sql_path.read_text(encoding="utf-8")
    logger.info("Ejecutando archivo SQL: %s", sql_path)
    with engine.begin() as conn:
        conn.execute(text(sql_content))


def query_to_dataframe(engine: Engine, query: str) -> pd.DataFrame:
    """Ejecuta una consulta SQL de lectura y devuelve un DataFrame."""
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn)
