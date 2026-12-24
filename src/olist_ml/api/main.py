"""API REST de FastAPI para inferencia de retrasos en entregas de Olist."""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, Query

from olist_ml.api.errors import ModelNotLoadedError, register_exception_handlers
from olist_ml.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    DeliveryFeaturesInput,
    ForecastResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from olist_ml.features.build_features import FEATURE_COLS
from olist_ml.models.forecast import predict_from_artifacts
from olist_ml.models.register_mlflow import load_production_model
from olist_ml.utils.config import get_settings
from olist_ml.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)


def _load_threshold(meta_path: Path = Path("artifacts/tuned_metadata.json")) -> float:
    """Lee el umbral de decisión desde tuned_metadata.json si existe."""
    if meta_path.is_file():
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return float(data.get("threshold", 0.5))
    return 0.5


def create_app(
    model: Any | None = None,
    threshold: float | None = None,
    load_on_startup: bool = True,
) -> FastAPI:
    """Construye la aplicación FastAPI (inyectable para pruebas unitarias)."""
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if model is not None:
            app.state.model = model
            app.state.threshold = threshold if threshold is not None else _load_threshold()
        elif load_on_startup:
            try:
                app.state.model = load_production_model(
                    model_name=settings.mlflow_model_name,
                    alias="production",
                    tracking_uri=settings.mlflow_tracking_uri,
                )
                app.state.threshold = threshold if threshold is not None else _load_threshold()
                logger.info(
                    "Modelo '%s@production' cargado (umbral=%.4f)",
                    settings.mlflow_model_name,
                    app.state.threshold,
                )
            except Exception as exc:
                logger.exception("No se pudo cargar el modelo en startup: %s", exc)
                app.state.model = None
                app.state.threshold = 0.5
        else:
            app.state.model = None
            app.state.threshold = 0.5
        yield

    app = FastAPI(
        title="Olist Delivery Delay API",
        version="0.1.0",
        description="Servicio de inferencia para predecir retrasos en entregas al comprar.",
        lifespan=lifespan,
    )
    app.state.model_name = settings.mlflow_model_name
    app.state.model_alias = "production"
    app.state.model = model
    app.state.threshold = threshold if threshold is not None else 0.5

    register_exception_handlers(app)

    def _predict_df(df: pd.DataFrame) -> list[PredictionResponse]:
        if app.state.model is None:
            raise ModelNotLoadedError("El modelo no está cargado en el servidor.")
        probas = app.state.model.predict_proba(df[FEATURE_COLS])[:, 1]
        thr = float(app.state.threshold)
        return [
            PredictionResponse(
                late_probability=round(float(p), 6),
                is_late_predicted=int(p >= thr),
                threshold=thr,
                model_name=app.state.model_name,
                model_alias=app.state.model_alias,
            )
            for p in probas
        ]

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok", model_loaded=app.state.model is not None)

    @app.get("/v1/model/info", response_model=ModelInfoResponse, tags=["model"])
    def model_info() -> ModelInfoResponse:
        if app.state.model is None:
            raise ModelNotLoadedError("El modelo no está cargado en el servidor.")
        return ModelInfoResponse(
            model_name=app.state.model_name,
            model_alias=app.state.model_alias,
            threshold=float(app.state.threshold),
            feature_count=len(FEATURE_COLS),
            features=FEATURE_COLS,
        )

    @app.post("/v1/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(payload: DeliveryFeaturesInput) -> PredictionResponse:
        df = pd.DataFrame([payload.model_dump()])
        result = _predict_df(df)[0]
        logger.info(
            "Predicción generada: prob=%.4f pred=%d thr=%.4f",
            result.late_probability,
            result.is_late_predicted,
            result.threshold,
        )
        return result

    @app.post("/v1/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
    def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        df = pd.DataFrame([item.model_dump() for item in payload.items])
        preds = _predict_df(df)
        logger.info("Predicción batch generada para %d registros.", len(preds))
        return BatchPredictionResponse(count=len(preds), predictions=preds)

    @app.get("/v1/forecast", response_model=ForecastResponse, tags=["forecast"])
    def forecast(
        horizon: int = Query(default=14, ge=1, le=30, description="Días a pronosticar"),
    ) -> ForecastResponse:
        try:
            payload = predict_from_artifacts(horizon=horizon)
        except FileNotFoundError as exc:
            raise ModelNotLoadedError(str(exc)) from exc
        logger.info("Forecast generado para los próximos %d días.", horizon)
        return ForecastResponse(**payload)

    return app


app = create_app()
