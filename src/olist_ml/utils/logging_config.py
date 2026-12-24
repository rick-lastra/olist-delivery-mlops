"""Configuración de logging estructurado para todo el paquete."""

import logging


def configure_logging(level: str = "INFO") -> None:
    """Configura el formato y nivel global de logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
