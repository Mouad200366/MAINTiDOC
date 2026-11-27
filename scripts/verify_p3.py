"""Vérification P3 réelle, sans régénérer les descriptions déjà mises en cache."""
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np

from maintidoc.config import PROJECT_ROOT
from maintidoc.indexing.corpus import load_corpus, local_asset
from maintidoc.indexing.embeddings import BGEEncoder, ClipEncoder, OllamaClient, load_registry
from maintidoc.indexing.pipeline import index_manifest
from maintidoc.indexing.resources import ResourceMonitor
from maintidoc.indexing.retrieval import compact_results
from maintidoc.indexing.store import VectorStore
from maintidoc.indexing.vectors import validate_vector
from verify_p2 import junit_summary

ROOT = PROJECT_ROOT
RESULTS = ROOT / "results"


def run(args):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=600)


def test_group(name, args):
    output = RESULTS / (name + ".xml")
    result = run([sys.executable, "-m", "pytest", *args, "-q", "--junitxml", str(output)])
    return {**junit_summary(output), "return_code": result.returncode}


def validate_database_vectors(store, document_id):
    output = {}
    with store.connection() as conn:
        for table, dimension in [("text_vectors", 1024), ("visual_vectors", 512)]:
            rows = conn.execute(
                f"SELECT v.vector_id,v.embedding FROM maintidoc.{table} v "
                "JOIN maintidoc.elements e USING(element_id) WHERE e.document_id=%s",
                (document_id,)).fetchall()
            vectors = [validate_vector(row["embedding"], dimension, normalize=False) for row in rows]
            norms = [float(np.linalg.norm(vector)) for vector in vectors]
            output[table] = {
                "count": len(rows), "expected_dimension": dimension,
                "observed_dimensions": sorted({len(vector) for vector in vectors}),
                "all_finite": all(np.isfinite(vector).all() for vector in vectors),
                "all_nonzero": all(norm > 1e-12 for norm in norms),
                "norm_min": min(norms, default=0), "norm_max": max(norms, default=0),
                "unique_vector_ids": len({row["vector_id"] for row in rows}) == len(rows),
            }
    return output


def evaluate(registry, corpus, store, keys):
    definitions = json.loads((ROOT / "tests/fixtures/p3_retrieval_queries.json").read_text(encoding="utf-8"))
    text_vectors = []
    encoder = None
    try:
        with ResourceMonitor() as monitor:
            encoder = BGEEncoder(registry)
            for start in range(0, len(definitions), 2):
                text_vectors.extend(encoder.encode([q["query"] for q in definitions[start:start+2]]))
        text_resources = monitor.evidence()
        text_runtime = {"cpu_fallbacks": encoder.cpu_fallbacks, "runtime_samples": encoder.runtime_samples}
    finally:
        if encoder:
            encoder.close()
    clip = None
    try:
        with ResourceMonitor() as monitor:
            clip = ClipEncoder(registry, "text")
            visual_query_vectors = clip.encode([q["query"] for q in definitions])
        visual_resources = monitor.evidence()
        visual_runtime = clip.evidence()
    finally:
        if clip:
            clip.close()
    doc = corpus["manifest"]["document_id"]
    results = []
    unauthorized = []
    for definition, text_vector, visual_vector in zip(definitions, text_vectors, visual_query_vectors):
        ranked = {
            "text": compact_results(store.search(text_vector, keys["text"], ["academic-demo"],
                                                document_id=doc, top_k=5)),
            "table": compact_results(store.search(text_vector, keys["text"], ["academic-demo"],
                                                 document_id=doc, element_type="table", top_k=5)),
            "visual": compact_results(store.search(visual_vector, keys["visual"], ["academic-demo"],
                                                  document_id=doc, kind="visual", top_k=5)),
        }
        primary = ranked[definition["primary_mode"]]
        first_relevant = next((r["rank"] for r in primary if r["page_number"] in definition["relevant_pages"]), None)
        results.append({
            **definition, "requested_top_k": 5, "rankings": ranked,
            "first_relevant_rank": first_relevant,
            "top1_on_relevant_page": bool(primary and primary[0]["page_number"] in definition["relevant_pages"]),
            "relevant_page_in_returned_top5": first_relevant is not None,
        })
        unauthorized.append({
            "query": definition["query"],
            "text_count": len(store.search(text_vector, keys["text"], ["unauthorized-demo"], document_id=doc)),
            "visual_count": len(store.search(visual_vector, keys["visual"], ["unauthorized-demo"],
                                           document_id=doc, kind="visual")),
        })
    # Requête issue d'une image intégrée non indexée séparément, avec parent déduit de la provenance.
    source = next(e for e in corpus["elements"]
                  if e["metadata"]["element_role"] == "embedded_image"
                  and any(e["metadata"]["element_id"] in f["extracted_evidence"].get("component_element_ids", [])
                          for f in corpus["visual_elements"]))
    parent_ids = [f["metadata"]["element_id"] for f in corpus["visual_elements"]
                  if source["metadata"]["element_id"] in f["extracted_evidence"].get("component_element_ids", [])]
    query_path = source["extracted_evidence"]["crop_path"]
    clip = None
    try:
        with ResourceMonitor() as monitor:
            clip = ClipEncoder(registry, "image")
            vector = clip.encode([local_asset(corpus["root"], query_path)])[0]
        image_resources = monitor.evidence()
        image_runtime = clip.evidence()
    finally:
        if clip:
            clip.close()
    image_ranked = compact_results(store.search(vector, keys["visual"], ["academic-demo"],
                                                document_id=doc, kind="visual", top_k=5))
    return {
        "queries": results,
        "summary": {
            "query_count": len(results),
            "primary_top1_hits": sum(q["top1_on_relevant_page"] for q in results),
            "primary_top5_hits": sum(q["relevant_page_in_returned_top5"] for q in results),
            "mean_reciprocal_rank": sum(1/q["first_relevant_rank"] if q["first_relevant_rank"] else 0
                                        for q in results)/len(results),
            "evaluation_limit": "6 questions d'un seul article ; pertinence évaluée par page, sans jeu indépendant.",
        },
        "unauthorized_access": {"tests": unauthorized,
                                "passed": all(r["text_count"] == r["visual_count"] == 0 for r in unauthorized)},
        "image_to_image": {
            "query_element_id": source["metadata"]["element_id"], "query_asset_path": query_path,
            "expected_parent_ids_from_source_relationships": parent_ids,
            "rankings": image_ranked,
            "parent_rank": next((r["rank"] for r in image_ranked if r["element_id"] in parent_ids), None),
        },
        "resources": {"bge_queries": text_resources, "clip_french_queries": visual_resources,
                      "clip_image_query": image_resources},
        "runtime": {"bge_queries": text_runtime, "clip_french_queries": visual_runtime,
                    "clip_image_query": image_runtime},
        "score_policy": "Scores BGE et CLIP séparés ; aucune comparaison ni somme entre espaces.",
    }



def final_audit(report):
    """ComplÃ©ter les preuves par des lectures locales, sans modÃ¨le ni rÃ©indexation."""
    from hashlib import file_digest
    import re
    from maintidoc.indexing.resources import snapshot
    tables = ["documents", "elements", "models", "descriptions", "description_sources",
              "text_vectors", "visual_vectors"]
    with VectorStore().connection() as conn:
        counts = {table: conn.execute("SELECT count(*) AS n FROM maintidoc." + table).fetchone()["n"]
                  for table in tables}
        columns = conn.execute(
            "SELECT c.relname AS table_name,format_type(a.atttypid,a.atttypmod) AS vector_type "
            "FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid "
            "JOIN pg_namespace n ON n.oid=c.relnamespace "
            "WHERE n.nspname='maintidoc' AND c.relname IN ('text_vectors','visual_vectors') "
            "AND a.attname='embedding' ORDER BY c.relname"
        ).fetchall()
        statuses = conn.execute(
            "SELECT page_number,extraction_status FROM maintidoc.elements "
            "WHERE document_id=%s AND element_type='table' ORDER BY page_number",
            (report["indexing"]["first_completed_run"]["document_id"],)).fetchall()
        foreign_keys = conn.execute(
            "SELECT count(*) AS n FROM pg_constraint c JOIN pg_namespace n ON n.oid=c.connamespace "
            "WHERE n.nspname='maintidoc' AND c.contype='f'"
        ).fetchone()["n"]
    p2 = json.loads((RESULTS / "p2_verification.json").read_text(encoding="utf-8"))
    filename = report["retrieval_evaluation"]["queries"][0]["rankings"]["text"][0]["source_filename"]
    with (ROOT / "data/raw" / Path(filename).name).open("rb") as stream:
        original_hash = file_digest(stream, "sha256").hexdigest()
    audit = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_row_counts": counts,
        "vector_column_types": {row["table_name"]: row["vector_type"] for row in columns},
        "foreign_key_count": foreign_keys,
        "persisted_table_statuses": [dict(row) for row in statuses],
        "original_pdf_fingerprint_unchanged": original_hash == p2["document"]["sha256"],
        "resource_snapshot": {key:value for key,value in snapshot().items() if key != "elapsed_time"},
    }
    cli_path = RESULTS / "p3_cli_smoke.json"
    if cli_path.is_file():
        cli = json.loads(cli_path.read_text(encoding="utf-8-sig"))
        audit["cli_smoke"] = {"mode":cli["mode"],"result_count":len(cli["results"]),
                              "top1_page":cli["results"][0]["page_number"]}
    serialization = json.dumps(report, ensure_ascii=False)
    audit["sensitive_machine_paths_detected"] = bool(re.search(r"[A-Za-z]:[\\/]+Users[\\/]", serialization))
    audit["passed"] = (
        audit["original_pdf_fingerprint_unchanged"]
        and audit["vector_column_types"] == {"text_vectors":"vector(1024)","visual_vectors":"vector(512)"}
        and all(row["extraction_status"] == "partial" for row in statuses)
        and not audit["sensitive_machine_paths_detected"]
    )
    report["final_audit"] = audit
    report["checks_passed"] = report["checks_passed"] and audit["passed"]
    if not report["checks_passed"]:
        report["status"] = "failed"
    return report



def main():
    started = time.perf_counter()
    report = {
        "milestone": "P3", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "embeddings_indexing_retrieval_only", "unresolved_limitations": [],
    }
    try:
        registry = load_registry()
        p2 = json.loads((RESULTS / "p2_verification.json").read_text(encoding="utf-8"))
        manifest_path = ROOT / p2["processed_directory"] / "manifest.json"
        corpus = load_corpus(manifest_path)
        store = VectorStore()
        doc = corpus["manifest"]["document_id"]
        first_path = RESULTS / "p3_first_completed_index.json"
        first = json.loads(first_path.read_text(encoding="utf-8")) if first_path.is_file() else None
        if first is None or first.get("status") != "passed" or first.get("document_id") != doc:
            first = index_manifest(manifest_path, registry, store,
                                   progress=lambda item: print(json.dumps(item), flush=True))
            first_path.write_text(json.dumps(first, ensure_ascii=False, indent=2), encoding="utf-8")
        before = store.counts(doc)
        with store.connection() as conn:
            first_pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
        second = index_manifest(manifest_path, registry, store)
        (RESULTS / "p3_second_index.json").write_text(json.dumps(second,ensure_ascii=False,indent=2),encoding="utf-8")
        after = store.counts(doc)
        with VectorStore().connection() as conn:
            second_pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
        report["indexing"] = {
            "first_completed_run": first, "second_run": second,
            "unchanged_database_counts": before == after == first["database_counts"],
            "no_description_regeneration": second["stages"]["qwen"]["generated"] == 0,
            "no_embedding_regeneration": (second["stages"]["bge"]["generated_vectors"] == 0
                                          and second["stages"]["clip_image"]["generated_vectors"] == 0),
        }
        report["database"] = {
            "document_counts": after,
            "persistence_after_reconnect": {"backend_pids_distinct": first_pid != second_pid,
                                          "counts_unchanged": before == VectorStore().counts(doc)},
            "vector_validation": validate_database_vectors(store, doc),
        }
        report["models"] = registry
        report["dependencies"] = dict(sorted((d.metadata["Name"], d.version) for d in metadata.distributions()
                                             if d.metadata.get("Name")))
        report["python_version"] = ".".join(map(str, sys.version_info[:3]))
        import torch
        report["cuda"] = {
            "available": torch.cuda.is_available(), "torch_version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
        pip = run([sys.executable, "-m", "pip", "check"])
        report["pip_check"] = {"return_code": pip.returncode, "passed": pip.returncode == 0}
        print(json.dumps({"stage": "retrieval_evaluation"}), flush=True)
        report["retrieval_evaluation"] = evaluate(registry, corpus, store, first["model_keys"])
        report["tests"] = {
            "p1": test_group("p3-check-p1", ["tests/test_config.py", "tests/test_db_integration.py"]),
            "p2": test_group("p3-check-p2", ["tests/test_p2_unit.py", "tests/test_p2_document_integration.py"]),
            "p3_unit": test_group("p3-check-unit", ["tests/test_p3_unit.py"]),
            "p3_database": test_group("p3-check-db", ["tests/test_p3_db_integration.py"]),
            "p3_real_models": test_group("p3-check-real", ["tests/test_p3_real_models.py"]),
        }
        client = OllamaClient()
        try:
            loaded = client.active_models()
            tags = client.request("/api/tags")["models"]
        finally:
            client.close()
        initial = json.loads((RESULTS / "p3_provisioning.json").read_text(encoding="utf-8"))
        report["downloads"] = {
            "ollama": initial["models"],
            "huggingface": json.loads((RESULTS / "p3_hf_provisioning.json").read_text(encoding="utf-8")),
            "initial_ollama_models_preserved": set(initial["initial_models"]) <= {m["name"] for m in tags},
            "ollama_models_loaded_at_end": [m["name"] for m in loaded],
        }
        report["description_samples"] = first["description_samples"]
        report["description_quality_review"] = [
            {"page_number": 4, "issue": "La phrase sur les deux composants connectés par des flèches est ambiguë : les schémas gauche/droite ne sont pas reliés entre eux.",
             "policy": "Sortie générée originale conservée, distincte des preuves extraites."},
            {"page_number": 9, "issue": "La description écrit epsilon_s au lieu de l'indice ls visible ; transcription mathématique approximative.",
             "policy": "Ne pas utiliser la description comme preuve de valeur ou de notation."},
        ]
        report["unresolved_limitations"] = [
            "Les trois tableaux restent partial ; aucun statut complete n'est imputé.",
            "Descriptions générées courtes, non validées automatiquement ; deux approximations relevées lors de la revue.",
            "CLIP utilise son prétraitement standard ; les détails fins des tableaux peuvent être perdus à 224 pixels.",
            registry["clip_image"]["license"] + " pour la copie CLIP ; licence MIT du projet OpenAI amont référencée séparément.",
            "Évaluation limitée à six questions d'un seul article ; résultats par page et non par réponse.",
            "Les groupes sont fournis par l'appelant ; aucune authentification d'interface en P3.",
        ]
        initial_failure_path = RESULTS / "p3_initial_index_failure.json"
        if initial_failure_path.is_file():
            report["resolved_execution_issue"] = {
                "initial_evidence": json.loads(initial_failure_path.read_text(encoding="utf-8")),
                "resolution": "Description conservée en cache ; écritures des descriptions après déchargement Qwen.",
                "outcome": "completed indexing and subsequent database operations succeeded",
            }
        vectors_ok = all(v["observed_dimensions"] == [v["expected_dimension"]]
                         and v["all_finite"] and v["all_nonzero"] and v["unique_vector_ids"]
                         for v in report["database"]["vector_validation"].values())
        metadata_ok = all(e["metadata"]["extraction_status"] == "partial"
                          for e in corpus["elements"] if e["metadata"]["element_type"] == "table")
        checks = [
            vectors_ok, metadata_ok, pip.returncode == 0,
            report["indexing"]["unchanged_database_counts"],
            report["indexing"]["no_description_regeneration"],
            report["indexing"]["no_embedding_regeneration"],
            report["database"]["persistence_after_reconnect"]["counts_unchanged"],
            report["retrieval_evaluation"]["unauthorized_access"]["passed"],
            all(t["return_code"] == 0 and t["skipped"] == 0 for t in report["tests"].values()),
            not loaded, report["downloads"]["initial_ollama_models_preserved"],
        ]
        report["checks_passed"] = all(checks)
        report["status"] = "passed_with_limitations" if all(checks) else "failed"
    except Exception as exc:
        report["status"] = "failed"
        report["checks_passed"] = False
        report["failure_type"] = type(exc).__name__
    if report["checks_passed"]:
        report = final_audit(report)
    report["verification_seconds"] = round(time.perf_counter()-started, 3)
    (RESULTS / "p3_verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({
        "status": report["status"], "database": report.get("database",{}).get("document_counts"),
        "retrieval": report.get("retrieval_evaluation",{}).get("summary"),
        "tests": {name: {k:r[k] for k in ["passed","failed","errors","skipped"]}
                  for name,r in report.get("tests",{}).items()},
        "failure_type": report.get("failure_type"),
    },ensure_ascii=True,indent=2))
    return 0 if report["checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
