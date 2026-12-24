"""Pruebas unitarias para evaluación y selección de umbral."""

import numpy as np

from olist_ml.models.evaluate import compute_metrics, find_best_threshold


def test_find_best_threshold_separable() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_proba = np.array([0.05, 0.1, 0.2, 0.7, 0.85, 0.95])
    thr, f1 = find_best_threshold(y_true, y_proba)
    assert 0.2 < thr <= 0.7
    assert f1 == 1.0


def test_compute_metrics_confusion_matrix() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.8, 0.4, 0.9])
    metrics = compute_metrics(y_true, y_proba, threshold=0.5)
    assert (metrics.tn, metrics.fp, metrics.fn, metrics.tp) == (1, 1, 1, 1)
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5
