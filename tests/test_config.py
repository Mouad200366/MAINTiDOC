"""Tests unitaires : aucune connexion réseau ni lecture du véritable .env."""
import os

import pytest

from maintidoc.config import load_settings


def test_defaults_and_secret_redaction(tmp_path):
    settings = load_settings(tmp_path / "absent", {"MAINTIDOC_DB_PASSWORD": "synthetic-test-secret"})
    assert (settings.host, settings.port, settings.dbname, settings.user) == (
        "127.0.0.1", 5433, "maintidoc", "maintidoc"
    )
    assert "synthetic-test-secret" not in repr(settings)
    assert settings.connection_kwargs()["password"] == "synthetic-test-secret"


def test_env_file_and_process_precedence_without_mutation(tmp_path):
    path = tmp_path / ".env"
    path.write_text("MAINTIDOC_DB_PASSWORD=synthetic-file-secret\n", encoding="utf-8")
    before = dict(os.environ)
    assert load_settings(path, {}).password == "synthetic-file-secret"
    assert load_settings(path, {"MAINTIDOC_DB_PASSWORD": "synthetic-override"}).password == "synthetic-override"
    assert dict(os.environ) == before


@pytest.mark.parametrize("value", ["", "change_me", "password"])
def test_missing_or_placeholder_password(tmp_path, value):
    with pytest.raises(ValueError, match="mot de passe"):
        load_settings(tmp_path / "absent", {"MAINTIDOC_DB_PASSWORD": value})


@pytest.mark.parametrize("value", ["abc", "0", "5432", "65536"])
def test_invalid_or_unsafe_port(tmp_path, value):
    with pytest.raises(ValueError):
        load_settings(tmp_path / "absent", {
            "MAINTIDOC_DB_PASSWORD": "synthetic", "MAINTIDOC_DB_PORT": value,
        })


@pytest.mark.parametrize("key,value", [
    ("HOST", "example.org"), ("NAME", "postgres"), ("USER", "postgres"),
])
def test_rejects_other_database_targets(tmp_path, key, value):
    with pytest.raises(ValueError):
        load_settings(tmp_path / "absent", {
            "MAINTIDOC_DB_PASSWORD": "synthetic", f"MAINTIDOC_DB_{key}": value,
        })


def test_no_dotenv_variable_expansion(tmp_path):
    path = tmp_path / ".env"
    path.write_text("MAINTIDOC_DB_PASSWORD=${UNSET_TEST_VARIABLE}\n", encoding="utf-8")
    assert load_settings(path, {}).password == "${UNSET_TEST_VARIABLE}"
