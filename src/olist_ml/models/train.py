"""Entrenamiento, comparación de modelos y evaluación temporal para is_late."""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from olist_ml.features.build_features import FEATURE_COLS, TARGET_COL, temporal_split
from olist_ml.models.evaluate import compute_metrics, find_best_threshold
from olist_ml.utils.config import get_settings
from olist_ml.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)

VAL_START = "2018-05-01"
TEST_START = "2018-07-01"


def build_preprocessor(scale: bool) -> ColumnTransformer:
    """Construye el preprocesador numérico con imputación por mediana."""
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[("num", Pipeline(steps), FEATURE_COLS)],
        remainder="drop",
    )


def build_candidates(pos_weight: float, random_seed: int) -> dict[str, Pipeline]:
    """Devuelve el diccionario de pipelines candidatos a comparar."""
    return {
        "logreg_balanced": Pipeline(
            [
                ("prep", build_preprocessor(scale=True)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
        "hist_gb_balanced": Pipeline(
            [
                ("prep", build_preprocessor(scale=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        class_weight="balanced",
                        max_iter=300,
                        learning_rate=0.05,
                        max_depth=6,
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
        "lightgbm_balanced": Pipeline(
            [
                ("prep", build_preprocessor(scale=False)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=400,
                        learning_rate=0.03,
                        num_leaves=31,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        class_weight="balanced",
                        random_state=random_seed,
                        verbose=-1,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost_balanced": Pipeline(
            [
                ("prep", build_preprocessor(scale=False)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=400,
                        learning_rate=0.03,
                        max_depth=6,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=pos_weight,
                        eval_metric="aucpr",
                        random_state=random_seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "lightgbm_smote": ImbPipeline(
            [
                ("prep", build_preprocessor(scale=False)),
                ("smote", SMOTE(random_state=random_seed, sampling_strategy=0.3)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=400,
                        learning_rate=0.03,
                        num_leaves=31,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=random_seed,
                        verbose=-1,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def train_and_compare(
    data_path: Path = Path("data/processed/delivery_features.csv"),
    artifacts_dir: Path = Path("artifacts"),
    report_path: Path = Path("docs/model_comparison.csv"),
    val_start: str = VAL_START,
    test_start: str = TEST_START,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Ejecuta entrenamiento, CV interna, tuning de umbral en val y reporte en test."""
    df = pd.read_csv(data_path)
    train_df, val_df, test_df = temporal_split(df, val_start=val_start, test_start=test_start)

    x_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].to_numpy()
    x_val, y_val = val_df[FEATURE_COLS], val_df[TARGET_COL].to_numpy()
    x_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].to_numpy()

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    pos_weight = neg / max(pos, 1)
    logger.info("Ratio desbalance en train (neg/pos): %.2f", pos_weight)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_seed)
    candidates = build_candidates(pos_weight=pos_weight, random_seed=random_seed)

    results: list[dict[str, Any]] = []
    fitted_models: dict[str, tuple[Pipeline, float]] = {}

    for name, pipe in candidates.items():
        logger.info("Evaluando candidato: %s", name)
        cv_scores = cross_val_score(pipe, x_train, y_train, cv=cv, scoring="average_precision")

        pipe.fit(x_train, y_train)
        train_proba = pipe.predict_proba(x_train)[:, 1]
        val_proba = pipe.predict_proba(x_val)[:, 1]
        test_proba = pipe.predict_proba(x_test)[:, 1]

        best_thr, _ = find_best_threshold(y_val, val_proba)
        train_m = compute_metrics(y_train, train_proba, best_thr)
        val_m = compute_metrics(y_val, val_proba, best_thr)
        test_m = compute_metrics(y_test, test_proba, best_thr)

        results.append(
            {
                "model": name,
                "cv_pr_auc_mean": round(float(np.mean(cv_scores)), 4),
                "cv_pr_auc_std": round(float(np.std(cv_scores)), 4),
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
        fitted_models[name] = (pipe, best_thr)

    results_df = (
        pd.DataFrame(results).sort_values("val_pr_auc", ascending=False).reset_index(drop=True)
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(report_path, index=False)

    best_name = str(results_df.loc[0, "model"])
    best_pipe, best_thr = fitted_models[best_name]
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, artifacts_dir / "best_model.joblib")

    metadata = {
        "best_model": best_name,
        "threshold": round(best_thr, 4),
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
    (artifacts_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    logger.info("Mejor modelo por val_pr_auc: %s (umbral=%.4f)", best_name, best_thr)
    logger.info("Comparativa:\n%s", results_df.to_string(index=False))
    return results_df


def main() -> None:
    """Punto de entrada CLI para la Fase 3."""
    settings = get_settings()
    configure_logging(settings.log_level)
    train_and_compare(random_seed=settings.random_seed)


if __name__ == "__main__":
    main()
