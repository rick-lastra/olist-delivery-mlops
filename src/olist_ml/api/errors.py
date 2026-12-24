"""Excepciones personalizadas y handlers HTTP para FastAPI."""

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Se lanza cuando se intenta predecir sin un modelo cargado en memoria."""


def register_exception_handlers(app: FastAPI) -> None:
    """Registra los manejadores globales de excepciones en la app FastAPI."""

    @app.exception_handler(ModelNotLoadedError)
    async def model_not_loaded_handler(_: Request, exc: ModelNotLoadedError) -> JSONResponse:
        logger.error("Error de modelo no disponible: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": "model_unavailable", "detail": str(exc)},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        logger.warning("Payload inválido: %s", exc.errors())
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"error": "validation_error", "detail": exc.errors()},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Error interno no controlado: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "internal_server_error", "detail": "Error interno del servidor."},
        )
