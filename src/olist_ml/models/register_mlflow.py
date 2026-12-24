"""Registro del mejor modelo en MLflow Tracking y Model Registry."""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from olist_ml.features.build_features import FEATURE_COLS, TARGET_COL, temporal_split
from olist_ml.models.evaluate import compute_metrics
from olist_ml.utils.config import get_settings
from olist_ml.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)


def load_tuned_artifacts(artifacts_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Carga el pipeline entrenado y su metadata JSON desde artifacts/."""
    model_path = artifacts_dir / "best_model_tuned.joblib"
    meta_path = artifacts_dir / "tuned_metadata.json"

    if not model_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"Faltan artefactos en {artifacts_dir}. "
            "Ejecuta primero: python -m olist_ml.models.tune"
        )

    model = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return model, metadata


def build_confusion_payload(metrics_dict: dict[str, Any]) -> dict[str, int]:
    """Extrae la matriz de confusión en formato diccionario serializable."""
    return {
        "tn": int(metrics_dict["tn"]),
        "fp": int(metrics_dict["fp"]),
        "fn": int(metrics_dict["fn"]),
        "tp": int(metrics_dict["tp"]),
    }


def register_best_model(
    data_path: Path = Path("data/processed/delivery_features.csv"),
    artifacts_dir: Path = Path("artifacts"),
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    model_name: str | None = None,
    alias: str = "production",
) -> str:
    """Registra el modelo tuneado en MLflow y le asigna el alias indicado."""
    settings = get_settings()
    uri = tracking_uri or settings.mlflow_tracking_uri
    exp_name = experiment_name or settings.mlflow_experiment_delivery
    reg_name = model_name or settings.mlflow_model_name

    model, metadata = load_tuned_artifacts(artifacts_dir)
    df = pd.read_csv(data_path)
    _, _, test_df = temporal_split(
        df,
        val_start=metadata["val_start"],
        test_start=metadata["test_start"],
    )
    x_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL].to_numpy()
    test_proba = model.predict_proba(x_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_proba, threshold=float(metadata["threshold"]))

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(exp_name)

    signature = infer_signature(x_test.head(50), test_proba[:50])

    with mlflow.start_run(run_name=f"{metadata['best_model']}_register") as run:
        params = {
            "model_family": metadata["best_model"],
            "threshold": metadata["threshold"],
            "val_start": metadata["val_start"],
            "test_start": metadata["test_start"],
            "n_trials": metadata.get("n_trials", 30),
            **metadata.get("best_params", {}),
        }
        mlflow.log_params(params)

        mlflow.log_metrics(
            {
                "val_pr_auc": float(metadata["metrics_val"]["pr_auc"]),
                "val_f1": float(metadata["metrics_val"]["f1"]),
                "test_pr_auc": test_metrics.pr_auc,
                "test_roc_auc": test_metrics.roc_auc,
                "test_precision": test_metrics.precision,
                "test_recall": test_metrics.recall,
                "test_f1": test_metrics.f1,
            }
        )

        cm_path = artifacts_dir / "confusion_matrix_test.json"
        cm_payload = build_confusion_payload(
            {
                "tn": test_metrics.tn,
                "fp": test_metrics.fp,
                "fn": test_metrics.fn,
                "tp": test_metrics.tp,
            }
        )
        cm_path.write_text(json.dumps(cm_payload, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(cm_path), artifact_path="evaluation")
        mlflow.log_artifact(str(artifacts_dir / "tuned_metadata.json"), artifact_path="metadata")

        for csv_name in ("docs/model_comparison.csv", "docs/optuna_tuning.csv"):
            csv_path = Path(csv_name)
            if csv_path.is_file():
                mlflow.log_artifact(str(csv_path), artifact_path="reports")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            registered_model_name=reg_name,
        )
        version = str(model_info.registered_model_version)

    client = MlflowClient(tracking_uri=uri)
    client.set_registered_model_alias(name=reg_name, alias=alias, version=version)
    logger.info(
        "Modelo registrado: %s v%s con alias '@%s' (run_id=%s)",
        reg_name,
        version,
        alias,
        run.info.run_id,
    )
    return version


def load_production_model(
    model_name: str | None = None,
    alias: str = "production",
    tracking_uri: str | None = None,
) -> Any:
    """Carga el modelo desde MLflow Registry usando su alias."""
    settings = get_settings()
    mlflow.set_tracking_uri(tracking_uri or settings.mlflow_tracking_uri)
    name = model_name or settings.mlflow_model_name
    model_uri = f"models:/{name}@{alias}"
    logger.info("Cargando modelo desde %s", model_uri)
    return mlflow.sklearn.load_model(model_uri)


def main() -> None:
    """Punto de entrada CLI para la Fase 4."""
    settings = get_settings()
    configure_logging(settings.log_level)
    register_best_model()


if __name__ == "__main__":
    main()
