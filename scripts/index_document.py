"""Indexer un manifest P2 existant ; ne relance aucune extraction PDF."""
import argparse
from pathlib import Path
import json
import sys

from maintidoc.indexing.pipeline import index_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        result = index_manifest(args.manifest, progress=lambda item: print(json.dumps(item), flush=True))
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return 0
    except Exception as exc:
        print(f"Indexation impossible ({type(exc).__name__}).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
