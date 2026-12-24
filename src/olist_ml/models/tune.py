"""Tuning con Optuna y regularización fuerte para reducir overfitting temporal."""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from olist_ml.features.build_features import FEATURE_COLS, TARGET_COL, temporal_split
from olist_ml.models.evaluate import compute_metrics, find_best_threshold
from olist_ml.models.train import TEST_START, VAL_START, build_preprocessor
from olist_ml.utils.config import get_settings
from olist_ml.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _build_lgbm_pipeline(params: dict[str, Any], random_seed: int) -> Pipeline:
    """Construye un Pipeline de LightGBM regularizado."""
    return Pipeline(
        [
            ("prep", build_preprocessor(scale=False)),
            (
                "clf",
                LGBMClassifier(
                    **params,
                    subsample_freq=1,
                    class_weight="balanced",
                    random_state=random_seed,
                    verbose=-1,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _build_hgb_pipeline(params: dict[str, Any], random_seed: int) -> Pipeline:
    """Construye un Pipeline de HistGradientBoosting regularizado."""
    return Pipeline(
        [
            ("prep", build_preprocessor(scale=False)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    **params,
                    class_weight="balanced",
                    random_state=random_seed,
                ),
            ),
        ]
    )


def _suggest_lgbm_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 600, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "num_leaves": trial.suggest_int("num_leaves", 7, 31),
        "min_child_samples": trial.suggest_int("min_child_samples", 40, 250),
        "subsample": trial.suggest_float("subsample", 0.6, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-1, 20.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 50.0, log=True),
    }


def _suggest_hgb_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "max_iter": trial.suggest_int("max_iter", 150, 500, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 6),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 31),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 40, 250),
        "l2_regularization": trial.suggest_float("l2_regularization", 1.0, 50.0, log=True),
    }


def tune_model(
    model_name: str,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int,
    random_seed: int,
) -> tuple[Pipeline, dict[str, Any], float]:
    """Ejecuta Optuna maximizando val_pr_auc; devuelve (pipeline, params, best_val_pr_auc)."""
    suggest_fn = _suggest_lgbm_params if model_name == "lightgbm_tuned" else _suggest_hgb_params
    build_fn = _build_lgbm_pipeline if model_name == "lightgbm_tuned" else _build_hgb_pipeline

    def objective(trial: optuna.Trial) -> float:
        params = suggest_fn(trial)
        pipe = build_fn(params, random_seed)
        pipe.fit(x_train, y_train)
        val_proba = pipe.predict_proba(x_val)[:, 1]
        metrics = compute_metrics(y_val, val_proba, threshold=0.5)
        return metrics.pr_auc

    sampler = optuna.samplers.TPESampler(seed=random_seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    best_pipe = build_fn(best_params, random_seed)
    best_pipe.fit(x_train, y_train)
    logger.info(
        "%s -> mejor val_pr_auc=%.4f | params=%s",
        model_name,
        study.best_value,
        best_params,
    )
    return best_pipe, best_params, float(study.best_value)


def run_tuning(
    data_path: Path = Path("data/processed/delivery_features.csv"),
    artifacts_dir: Path = Path("artifacts"),
    report_path: Path = Path("docs/optuna_tuning.csv"),
    n_trials: int = 30,
    val_start: str = VAL_START,
    test_start: str = TEST_START,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Tuneo de LightGBM y HistGB con regularización fuerte y evaluación temporal."""
    df = pd.read_csv(data_path)
    train_df, val_df, test_df = temporal_split(df, val_start=val_start, test_start=test_start)

    x_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].to_numpy()
    x_val, y_val = val_df[FEATURE_COLS], val_df[TARGET_COL].to_numpy()
    x_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].to_numpy()

    results: list[dict[str, Any]] = []
    fitted: dict[str, tuple[Pipeline, dict[str, Any], float]] = {}

    for model_name in ("lightgbm_tuned", "hist_gb_tuned"):
        logger.info("Iniciando Optuna (%d trials) para %s...", n_trials, model_name)
        pipe, params, _ = tune_model(
            model_name=model_name,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            n_trials=n_trials,
            random_seed=random_seed,
        )
        train_proba = pipe.predict_proba(x_train)[:, 1]
        val_proba = pipe.predict_proba(x_val)[:, 1]
        test_proba = pipe.predict_proba(x_test)[:, 1]

        best_thr, _ = find_best_threshold(y_val, val_proba)
        train_m = compute_metrics(y_train, train_proba, best_thr)
        val_m = compute_metrics(y_val, val_proba, best_thr)
        test_m = compute_metrics(y_test, test_proba, best_thr)

        results.append(
            {
                "model": model_name,
                "train_pr_auc": round(train_m.pr_auc, 4),
                "val_pr_auc": round(val_m.pr_auc, 4),
                "overfit_gap": round(train_m.pr_auc - val_m.pr_auc, 4),
                "val_threshold": round(best_thr, 4),
                "val_f1": round(val_m.f1, 4),
                "test_pr_auc": round(test_m.pr_auc, 4),
                "test_roc_auc": round(test_m.roc_auc, 4),
                "test_precision": round(test_m.precision, 4),
                "test_recall": round(test_m.recall, 4),
                "test_f1": round(test_m.f1, 4),
                "test_tn": test_m.tn,
                "test_fp": test_m.fp,
                "test_fn": test_m.fn,
                "test_tp": test_m.tp,
            }
        )
        fitted[model_name] = (pipe, params, best_thr)

    results_df = (
        pd.DataFrame(results).sort_values("val_pr_auc", ascending=False).reset_index(drop=True)
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(report_path, index=False)

    best_name = str(results_df.loc[0, "model"])
    best_pipe, best_params, best_thr = fitted[best_name]
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, artifacts_dir / "best_model_tuned.joblib")

    metadata = {
        "best_model": best_name,
        "best_params": best_params,
        "threshold": round(best_thr, 4),
        "n_trials": n_trials,
        "val_start": val_start,
        "test_start": test_start,
        "feature_cols": FEATURE_COLS,
        "metrics_val": {
            "pr_auc": float(results_df.loc[0, "val_pr_auc"]),
            "f1": float(results_df.loc[0, "val_f1"]),
        },
        "metrics_test": {
            "pr_auc": float(results_df.loc[0, "test_pr_auc"]),
            "roc_auc": float(results_df.loc[0, "test_roc_auc"]),
            "precision": float(results_df.loc[0, "test_precision"]),
            "recall": float(results_df.loc[0, "test_recall"]),
            "f1": float(results_df.loc[0, "test_f1"]),
        },
    }
    (artifacts_dir / "tuned_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    logger.info("Mejor modelo tuneado: %s (umbral=%.4f)", best_name, best_thr)
    logger.info("Resultados tuning:\n%s", results_df.to_string(index=False))
    return results_df


def main() -> None:
    """Punto de entrada CLI para el tuning con Optuna."""
    settings = get_settings()
    configure_logging(settings.log_level)
    run_tuning(random_seed=settings.random_seed)


if __name__ == "__main__":
    main()
