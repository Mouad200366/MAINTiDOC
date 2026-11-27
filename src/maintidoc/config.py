"""Configuration locale explicite ; aucun secret dans les représentations."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
import os

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREFIX = "MAINTIDOC_DB_"


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    dbname: str
    user: str
    password: str = field(repr=False)

    def connection_kwargs(self) -> dict:
        return {
            "host": self.host, "port": self.port, "dbname": self.dbname,
            "user": self.user, "password": self.password,
            "connect_timeout": 5, "application_name": "maintidoc-p1",
        }


def load_settings(
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Priorité aux variables du processus, sans modifier os.environ."""
    path = PROJECT_ROOT / ".env" if env_file is None else env_file
    values = dict(dotenv_values(path, interpolate=False)) if path.is_file() else {}
    source = os.environ if environ is None else environ
    values.update({k: v for k, v in source.items() if k.startswith(PREFIX)})

    def get(key: str, default: str) -> str:
        value = values.get(PREFIX + key)
        return default if value is None else value

    try:
        port = int(get("PORT", "5433"))
    except (ValueError, TypeError):
        raise ValueError("MAINTIDOC_DB_PORT doit être un entier.") from None
    # Garde-fou P1 : aucune initialisation du PostgreSQL existant sur 5432.
    if get("HOST", "127.0.0.1") != "127.0.0.1" or port != 5433:
        raise ValueError("P1 exige la base locale dédiée sur 127.0.0.1:5433.")
    if get("NAME", "maintidoc") != "maintidoc" or get("USER", "maintidoc") != "maintidoc":
        raise ValueError("P1 exige la base et l'utilisateur maintidoc.")
    password = get("PASSWORD", "")
    if not password or password.strip().lower() in {"change_me", "changeme", "password"}:
        raise ValueError("Définir un mot de passe local dans .env.")
    return Settings("127.0.0.1", port, "maintidoc", "maintidoc", password)
