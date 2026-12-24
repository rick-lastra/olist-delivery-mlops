#!/usr/bin/env bash
set -euo pipefail

echo "[1/4] Generando dataset reproducible de features..."
python -m olist_ml.features.build_features

echo "[2/4] Entrenando y comparando modelos base..."
python -m olist_ml.models.train

echo "[3/4] Ejecutando tuning regularizado con Optuna..."
python -m olist_ml.models.tune

echo "[4/4] Registrando mejor modelo en MLflow con alias @production..."
python -m olist_ml.models.register_mlflow

echo "Pipeline completado correctamente."