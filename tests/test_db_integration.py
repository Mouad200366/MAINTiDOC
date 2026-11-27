"""Tests d'intégration : Docker doit être démarré et PGVector initialisé."""
import pytest

from maintidoc.config import load_settings
from maintidoc.db import connect, verify_database

pytestmark = pytest.mark.integration


def test_database_connection_and_identity():
    with connect(load_settings()) as conn:
        row = conn.execute("SELECT current_database(), current_user, 1").fetchone()
    assert row == ("maintidoc", "maintidoc", 1)


def test_pgvector_similarity_and_temporary_cleanup():
    result = verify_database(load_settings())
    assert result["pgvector_version"]
    assert result["similarity"]["actual_nearest_id"] == 1
    assert [r["cosine_similarity"] for r in result["similarity"]["matches"]] == [1.0, 0.0, -1.0]
    assert result["temporary_table_removed"] is True
