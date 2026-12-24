"""Configuración centralizada leída desde variables de entorno."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Parámetros de conexión y rutas del proyecto."""

    database_url: str = "postgresql+psycopg://olist:changeme@localhost:5432/olist_ml"
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_delivery: str = "olist-delivery-late"
    mlflow_model_name: str = "olist-delivery-classifier"
    raw_data_dir: Path = Path("data/raw")
    sql_dir: Path = Path("sql")
    log_level: str = "INFO"
    random_seed: int = 42

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


def get_settings() -> Settings:
    """Devuelve la instancia de configuración actual."""
    return Settings()
