"""Esquemas Pydantic de entrada y salida para la API de predicción."""

from pydantic import BaseModel, Field


class DeliveryFeaturesInput(BaseModel):
    """Features conocidas al momento de la compra (sin datos post-compra)."""

    estimated_delivery_days: float = Field(..., gt=0, description="Días estimados de entrega")
    purchase_dow: int = Field(..., ge=0, le=6, description="Día de semana (0=domingo, 6=sábado)")
    purchase_month: int = Field(..., ge=1, le=12, description="Mes de compra (1-12)")
    purchase_hour: int = Field(..., ge=0, le=23, description="Hora de compra (0-23)")
    is_weekend: int = Field(..., ge=0, le=1, description="1 si fue fin de semana, 0 si no")
    n_items: int = Field(..., ge=1, description="Cantidad de ítems en el pedido")
    n_sellers: int = Field(..., ge=1, description="Cantidad de vendedores distintos")
    total_price: float = Field(..., ge=0, description="Precio total de los ítems")
    total_freight: float = Field(..., ge=0, description="Valor total del flete")
    freight_ratio: float = Field(..., ge=0, description="Relación flete / precio")
    total_weight_g: float = Field(..., ge=0, description="Peso total en gramos")
    weight_per_item: float = Field(..., ge=0, description="Peso promedio por ítem en gramos")
    total_volume_cm3: float = Field(..., ge=0, description="Volumen total en cm3")
    density_g_cm3: float | None = Field(default=None, ge=0, description="Densidad en g/cm3")
    same_state: int = Field(..., ge=0, le=1, description="1 si cliente y vendedor mismo estado")
    haversine_km: float | None = Field(default=None, ge=0, description="Distancia en km")
    seller_prev_orders: int = Field(..., ge=0, description="Pedidos previos del vendedor")
    seller_prev_late_rate: float = Field(
        ..., ge=0, le=1, description="Tasa histórica previa de retrasos del vendedor"
    )


class PredictionResponse(BaseModel):
    """Resultado individual de predicción de retraso."""

    late_probability: float
    is_late_predicted: int
    threshold: float
    model_name: str
    model_alias: str


class BatchPredictionRequest(BaseModel):
    """Lote de pedidos para inferencia en batch."""

    items: list[DeliveryFeaturesInput] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Resultados de inferencia en batch."""

    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Estado de salud del servicio."""

    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Metadatos básicos del modelo cargado."""

    model_name: str
    model_alias: str
    threshold: float
    feature_count: int
    features: list[str]


class ForecastDayItem(BaseModel):
    """Predicción diaria de volumen de pedidos."""

    date: str
    predicted_orders: float


class ForecastResponse(BaseModel):
    """Respuesta del endpoint de forecasting diario."""

    model_name: str
    last_observed_date: str
    horizon_days: int
    backtest_mae: float
    backtest_smape: float
    forecast: list[ForecastDayItem]
