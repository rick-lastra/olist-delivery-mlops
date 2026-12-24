"""Pruebas unitarias para el loader y utilidades SQL."""

from pathlib import Path

import pytest

from olist_ml.data.db import execute_sql_file
from olist_ml.data.loader import CSV_TABLE_MAP, validate_raw_files


def test_csv_table_map_has_nine_tables() -> None:
    """El dataset de Olist debe mapear exactamente 9 tablas."""
    assert len(CSV_TABLE_MAP) == 9


def test_validate_raw_files_missing_raises(tmp_path: Path) -> None:
    """Debe fallar explícitamente si faltan CSV en data/raw."""
    with pytest.raises(FileNotFoundError, match="Faltan archivos CSV"):
        validate_raw_files(tmp_path)


def test_validate_raw_files_success(tmp_path: Path) -> None:
    """Debe devolver todas las rutas cuando existen los 9 archivos."""
    for name in CSV_TABLE_MAP:
        (tmp_path / name).write_text("col\n1\n", encoding="utf-8")
    paths = validate_raw_files(tmp_path)
    assert len(paths) == 9


def test_execute_sql_file_missing_raises(tmp_path: Path) -> None:
    """Debe lanzar FileNotFoundError si el archivo SQL no existe."""
    with pytest.raises(FileNotFoundError):
        execute_sql_file(engine=None, sql_path=tmp_path / "nope.sql")  # type: ignore[arg-type]
