"""Pruebas unitarias para helpers de registro en MLflow."""

from pathlib import Path

import pytest

from olist_ml.models.register_mlflow import build_confusion_payload, load_tuned_artifacts


def test_build_confusion_payload_casts_to_int() -> None:
    payload = build_confusion_payload({"tn": 10.0, "fp": 2, "fn": 3, "tp": 1})
    assert payload == {"tn": 10, "fp": 2, "fn": 3, "tp": 1}
    assert all(isinstance(v, int) for v in payload.values())


def test_load_tuned_artifacts_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Faltan artefactos"):
        load_tuned_artifacts(tmp_path)
