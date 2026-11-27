"""Recherche locale P3 ; aucune génération de réponse."""
import argparse
from pathlib import Path
import json
import sys

from maintidoc.indexing.retrieval import Retriever, compact_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["text", "table", "text-image", "image-image"])
    parser.add_argument("query", help="Texte français ou chemin de l'image pour image-image")
    parser.add_argument("--access-group", action="append", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--document-id")
    args = parser.parse_args()
    try:
        retriever = Retriever()
        method = {"text": retriever.text, "table": retriever.table,
                  "text-image": retriever.text_to_image, "image-image": retriever.image_to_image}[args.mode]
        results = method(args.query, args.access_group, top_k=args.top_k, document_id=args.document_id)
        print(json.dumps({"mode": args.mode, "results": compact_results(results)},
                         ensure_ascii=True, indent=2))
        return 0
    except Exception as exc:
        print(f"Recherche impossible ({type(exc).__name__}).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
