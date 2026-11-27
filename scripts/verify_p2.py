"""Preuves d'exécution P2 ; aucune insertion applicative ni index vectoriel."""
from collections import defaultdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import json
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import pymupdf

from maintidoc.config import PROJECT_ROOT, load_settings
from maintidoc.db import connect
from maintidoc.ingestion import IngestionOptions, ingest_pdf, verify_assets
from maintidoc.ingestion.models import lexical_tokens
from maintidoc.ingestion.reference_validation import load_jsonl, validate_references

ROOT = PROJECT_ROOT
RESULTS = ROOT / "results"


def run(args):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=180)


def junit_summary(path):
    tree = ET.parse(path).getroot()
    suites = [tree] if tree.tag == "testsuite" else list(tree.iter("testsuite"))
    counts = {key: sum(int(s.get(key, 0)) for s in suites)
              for key in ["tests", "failures", "errors", "skipped"]}
    return {
        "total": counts["tests"], "failed": counts["failures"], "errors": counts["errors"],
        "skipped": counts["skipped"],
        "passed": counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"],
        "duration_seconds": round(sum(float(s.get("time", 0)) for s in suites), 3),
        "cases": [{"name": c.get("name"), "status":
                   "failed" if c.find("failure") is not None else
                   "error" if c.find("error") is not None else
                   "skipped" if c.find("skipped") is not None else "passed"}
                  for c in tree.iter("testcase")],
    }


def test_group(label, args):
    path = RESULTS / f"{label}.xml"
    result = run([sys.executable, "-m", "pytest", *args, "-q", "--junitxml", str(path)])
    summary = junit_summary(path)
    summary["return_code"] = result.returncode
    return summary


def database_snapshot():
    with connect(load_settings()) as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        rows = conn.execute(
            "SELECT schemaname, tablename FROM pg_tables "
            "WHERE schemaname NOT IN ('pg_catalog', 'information_schema') ORDER BY 1, 2"
        ).fetchall()
        version = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
    return {"persistent_tables": [list(row) for row in rows],
            "pgvector_version": version[0] if version else None}


def main():
    started = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    report = {
        "milestone": "P2", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "local_pdf_extraction_only", "unresolved_issues": [],
    }
    try:
        pdf = ROOT / "data/raw/attention is all you need.pdf"
        if not pdf.is_file():
            raise FileNotFoundError("PDF fourni absent")
        report["python_version"] = ".".join(map(str, sys.version_info[:3]))
        report["dependencies"] = dict(sorted(
            (d.metadata["Name"], d.version) for d in metadata.distributions() if d.metadata.get("Name")
        ))
        pip = run([sys.executable, "-m", "pip", "check"])
        report["pip_check"] = {"return_code": pip.returncode, "passed": pip.returncode == 0}
        before = database_snapshot()
        options = IngestionOptions(access_groups=("academic-demo",), document_kind="scientific_article")
        root, first = ingest_pdf(pdf, ROOT / "data/processed", options)
        _, manifest = ingest_pdf(pdf, ROOT / "data/processed", options)
        chunks = load_jsonl(root / "chunks.jsonl")
        pages = load_jsonl(root / "pages.jsonl")
        page_map = {p["metadata"]["page_number"]: p["text"] for p in pages}
        fixture = json.loads((ROOT / "tests/fixtures/attention_reference.json").read_text(encoding="utf-8"))
        references = validate_references(root, manifest, fixture)
        all_meta = [p["metadata"] for p in pages] + [c["metadata"] for c in chunks] + [
            e["metadata"] for e in manifest["elements"]]
        required = {"document_id", "document_version", "sha256", "source_filename",
                    "page_number", "element_id", "element_type", "caption", "bbox",
                    "asset_path", "extraction_method", "extraction_status",
                    "equipment_family", "authorized_access_groups", "document_kind"}
        metadata_valid = all(
            required <= m.keys() and 1 <= m["page_number"] <= manifest["page_count"]
            and m["sha256"] == manifest["sha256"] and m["authorized_access_groups"] == ["academic-demo"]
            and m["document_kind"] == "scientific_article" and m["equipment_family"] is None
            and m["element_type"] in {"text", "image", "table"}
            for m in all_meta
        )
        offsets_valid = all(
            page_map[c["metadata"]["page_number"]][c["start_char_idx"]:c["end_char_idx"]] == c["text"]
            for c in chunks
        )
        by_page = defaultdict(list)
        for c in chunks:
            by_page[c["metadata"]["page_number"]].append(c)
        overlap_counts = []
        for number, records in by_page.items():
            for previous, current in zip(records, records[1:]):
                end, start = previous["end_char_idx"], current["start_char_idx"]
                overlap_counts.append(len(lexical_tokens(page_map[number][start:end])) if start < end else 0)
        token_counts = [c["token_count"] for c in chunks]
        integrity = verify_assets(root, manifest)
        decoded_images = 0
        for asset in manifest["assets"]:
            if Path(asset["path"]).suffix.lower() in {".png", ".jpg", ".jpeg"}:
                pix = pymupdf.Pixmap(str(root / asset["path"]))
                if pix.width <= 0 or pix.height <= 0:
                    raise RuntimeError("Image vide")
                decoded_images += 1
        tables = [e for e in manifest["elements"] if e["metadata"]["element_type"] == "table"]
        report.update({
            "document": {key: manifest[key] for key in [
                "source_filename", "document_id", "sha256", "document_version", "document_kind",
                "equipment_family", "authorized_access_groups", "page_count", "text_character_count"]},
            "processed_directory": root.relative_to(ROOT).as_posix(),
            "counts": {key: manifest[key] for key in [
                "text_chunk_count", "embedded_image_count", "unique_embedded_asset_count",
                "logical_figure_count", "table_count"]},
            "tables": [{
                "label": t["label"], "page_number": t["metadata"]["page_number"],
                "extraction_status": t["metadata"]["extraction_status"],
                "extraction_method": t["metadata"]["extraction_method"],
                "column_count": len(t["grid"]["column_headers"]) if t["grid"] else 0,
                "physical_row_count": len(t["grid"]["rows"]) if t["grid"] else 0,
                "data_row_count": t["grid"].get("row_roles", []).count("data") if t["grid"] else 0,
                "spanning_or_ambiguous_cells": len(t["grid"]["merged_cells"]) if t["grid"] else 0,
                "asset_path": t["metadata"]["asset_path"], "crop_path": t["crop_path"],
                "limitations": t["limitations"],
                "detection_attempts": t["detection_attempts"],
            } for t in tables],
            "metadata_validation": {
                "checked_elements": len(all_meta), "required_fields_and_values_valid": metadata_valid,
                "all_pages_nonempty": all(p["text"].strip() for p in pages),
                "chunk_source_offsets_valid": offsets_valid,
                "unique_element_ids": len(manifest["element_ids"]) == len(set(manifest["element_ids"])),
            },
            "tokenizer": {
                **manifest["tokenizer"], "chunk_size": options.chunk_size,
                "chunk_overlap": options.chunk_overlap,
                "actual_chunk_tokens_min": min(token_counts, default=0),
                "actual_chunk_tokens_max": max(token_counts, default=0),
                "actual_chunk_tokens_median": statistics.median(token_counts) if token_counts else 0,
                "actual_adjacent_overlap_tokens": overlap_counts,
                "all_chunks_within_budget": all(n <= options.chunk_size for n in token_counts),
            },
            "reference_validation": references,
            "repeatability": {
                "same_element_ids": first["element_ids"] == manifest["element_ids"],
                "same_asset_hashes": first["assets"] == manifest["assets"],
                "first_ingestion_seconds": first["execution_seconds"],
                "second_ingestion_seconds": manifest["execution_seconds"],
            },
            "file_integrity": {**integrity, "decoded_image_files": decoded_images},
            "extraction_errors": manifest["errors"],
            "known_limitations": manifest["limitations"],
        })
        report["tests"] = {
            "p1_unit": test_group("p2-check-p1-unit", ["tests/test_config.py"]),
            "p1_integration": test_group("p2-check-p1-integration", ["tests/test_db_integration.py"]),
            "p2_unit": test_group("p2-check-unit", ["tests/test_p2_unit.py"]),
            "p2_document_integration": test_group("p2-check-document", ["tests/test_p2_document_integration.py"]),
        }
        after = database_snapshot()
        health = run(["docker", "inspect", "--format", "{{.State.Health.Status}}", "maintidoc-db"])
        report["p1_preservation"] = {
            "database_before": before, "database_after": after,
            "persistent_schema_unchanged": before == after,
            "container_health": health.stdout.strip() if health.returncode == 0 else "unavailable",
            "note": "Seuls les tests P1 existants utilisent leur fixture vectorielle temporaire ; aucune table applicative ni indexation.",
        }
        installed = {name.lower().replace("_", "-") for name in report["dependencies"]}
        forbidden = {"torch", "torchvision", "sentence-transformers", "clip", "open-clip-torch",
                     "langchain", "streamlit", "llama-index"}
        report["excluded_libraries_present"] = sorted(installed & forbidden)
        initial = RESULTS / "p2-unit-initial.xml"
        if initial.is_file():
            report["development_initial_test_run"] = junit_summary(initial)
        checks = [
            pip.returncode == 0, report["python_version"] == "3.11.9",
            references["all_passed"], metadata_valid, offsets_valid, integrity["passed"],
            not manifest["errors"], not report["excluded_libraries_present"],
            report["repeatability"]["same_element_ids"], report["repeatability"]["same_asset_hashes"],
            report["tokenizer"]["all_chunks_within_budget"],
            before == after, health.returncode == 0 and health.stdout.strip() == "healthy",
            all(t["return_code"] == 0 and t["skipped"] == 0 for t in report["tests"].values()),
        ]
        report["checks_passed"] = all(checks)
        report["unresolved_issues"] = [{
            "label": t["label"], "page_number": t["metadata"]["page_number"],
            "issue": "Structured extraction remains partial; see preserved geometry, spans and crops.",
        } for t in tables if t["metadata"]["extraction_status"] == "partial"]
        report["status"] = "passed_with_limitations" if all(checks) else "failed"
    except Exception as exc:
        report["status"] = "failed"
        report["checks_passed"] = False
        report["failure_type"] = type(exc).__name__
        report["unresolved_issues"].append({"issue": "Execution incomplete", "error_type": type(exc).__name__})
    report["total_verification_seconds"] = round(time.perf_counter() - started, 6)
    (RESULTS / "p2_verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": report["status"], "counts": report.get("counts"),
        "tests": {name: {key: t[key] for key in ["passed", "failed", "errors", "skipped"]}
                  for name, t in report.get("tests", {}).items()},
        "failure_type": report.get("failure_type"),
        "report": "results/p2_verification.json",
    }, ensure_ascii=True, indent=2))
    return 0 if report["checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
