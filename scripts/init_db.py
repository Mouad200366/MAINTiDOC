"""Activation idempotente de PGVector, y compris sur un volume déjà initialisé."""
from pathlib import Path
import sys

from maintidoc.config import load_settings
from maintidoc.db import connect


def main() -> int:
    try:
        settings = load_settings()
        sql = (Path(__file__).resolve().parent / "001_enable_vector.sql").read_text(encoding="utf-8")
        with connect(settings) as conn:
            conn.execute(sql)
        print("Extension vector activée ou déjà présente.")
        return 0
    except Exception as exc:
        # Ne jamais afficher les paramètres de connexion ni le message serveur brut.
        print(f"Initialisation impossible ({type(exc).__name__}).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
