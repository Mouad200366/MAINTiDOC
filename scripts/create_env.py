"""Génère .env sans afficher le secret et sans écraser un fichier existant."""
from pathlib import Path
import secrets

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    path = ROOT / ".env"
    if path.exists():
        print(".env existe déjà : conservé.")
        return
    contents = (
        "MAINTIDOC_DB_HOST=127.0.0.1\n"
        "MAINTIDOC_DB_PORT=5433\n"
        "MAINTIDOC_DB_NAME=maintidoc\n"
        "MAINTIDOC_DB_USER=maintidoc\n"
        f"MAINTIDOC_DB_PASSWORD={secrets.token_urlsafe(32)}\n"
    )
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(contents)
    print(".env généré ; mot de passe non affiché.")


if __name__ == "__main__":
    main()
