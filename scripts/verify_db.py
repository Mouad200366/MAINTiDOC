"""Vérifie la connexion et la recherche vectorielle, sans données permanentes."""
import json
import sys

from maintidoc.config import load_settings
from maintidoc.db import verify_database


def main() -> int:
    try:
        print(json.dumps(verify_database(load_settings()), ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"Vérification impossible ({type(exc).__name__}).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
