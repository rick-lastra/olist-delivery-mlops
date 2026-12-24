"""Pruebas básicas de humo para verificar el setup del paquete."""

import olist_ml


def test_package_imports() -> None:
    """Verifica que el paquete principal se pueda importar."""
    assert olist_ml is not None
