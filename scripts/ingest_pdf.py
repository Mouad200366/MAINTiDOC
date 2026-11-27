"""CLI d'ingestion d'un PDF arbitraire, sans appel réseau ni base de données."""
import argparse
from pathlib import Path
import json
import sys

from maintidoc.config import PROJECT_ROOT
from maintidoc.ingestion import IngestionOptions, ingest_pdf, verify_assets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--access-group", action="append", required=True,
                        help="Groupe explicite ; option répétable.")
    parser.add_argument("--document-kind", default="unspecified")
    parser.add_argument("--equipment-family")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument("--crop-dpi", type=int, default=144)
    args = parser.parse_args(argv)
    try:
        options = IngestionOptions(
            access_groups=tuple(args.access_group), document_kind=args.document_kind,
            equipment_family=args.equipment_family, chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap, crop_dpi=args.crop_dpi,
        )
        root, manifest = ingest_pdf(args.pdf, args.output, options)
        integrity = verify_assets(root, manifest)
        print(json.dumps({
            key: manifest[key] for key in ["source_filename", "document_id", "profile_id",
                "page_count", "text_chunk_count", "embedded_image_count",
                "logical_figure_count", "table_count", "execution_seconds"]
        } | {"integrity": integrity}, ensure_ascii=True, indent=2))
        return 0 if integrity["passed"] and not manifest["errors"] else 1
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Ingestion impossible ({type(exc).__name__}).", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
