"""Évaluation P4 réelle : fixtures distinctes des prompts et aucune écriture vectorielle."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
from pathlib import Path
import argparse
import json
import re
import sys
import time

from maintidoc.config import PROJECT_ROOT as ROOT
from maintidoc.indexing.corpus import load_corpus, local_asset
from maintidoc.indexing.embeddings import load_registry
from maintidoc.indexing.store import VectorStore
from maintidoc.rag.context import build_context
from maintidoc.rag.generation import GeneratorSession
from maintidoc.rag.pipeline import MultimodalRAG, PreparedRAG
from maintidoc.rag.schemas import RAGOptions


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def database_snapshot(store):
    """Empreintes en lecture seule : pas de vecteurs complets dans les résultats."""
    tables = ["documents", "elements", "models", "descriptions", "description_sources", "text_vectors", "visual_vectors"]
    with store.connection() as conn:
        counts = {table: conn.execute(f"SELECT count(*) AS n FROM maintidoc.{table}").fetchone()["n"] for table in tables}
        hashes = {}
        for table in tables:
            rows = conn.execute(f"SELECT to_jsonb(t)::text AS row FROM maintidoc.{table} t ORDER BY to_jsonb(t)::text").fetchall()
            hashes[table] = sha256("\n".join(row["row"] for row in rows).encode()).hexdigest()
        version = conn.execute("SELECT version() AS pg,(SELECT extversion FROM pg_extension WHERE extname='vector') AS vector").fetchone()
    return {"counts": counts, "table_content_sha256": hashes, "versions": dict(version)}


def score(scenario, result):
    response = result["response"]
    text = response["answer"] + " " + " ".join(c["claim"] for c in response["citations"])
    checks = {
        "expected_status": response["status"] in scenario["expected_status"],
        "expected_patterns": [bool(re.search(pattern, text)) for pattern in scenario["expected_patterns"]],
        "citation_on_expected_page": (bool(set(scenario["support_pages"]) & {c["page_number"] for c in response["citations"]}) if scenario["support_pages"] else None),
        "action_is_null": response["proposed_action"] is None,
        "all_citations_in_selected_context": all(c["evidence_id"] in result["diagnostics"].get("context", {}).get("selected_evidence_ids", []) for c in response["citations"]),
    }
    checks["fixture_checks_pass"] = (checks["expected_status"] and all(checks["expected_patterns"]) and checks["citation_on_expected_page"] is not False and checks["action_is_null"] and checks["all_citations_in_selected_context"])
    checks["limit"] = "Pattern/page checks only; semantic support requires separate inspection."
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--reuse-retrieval", type=Path, help="Réutiliser des classements mesurés sur la même base inchangée, sans réencoder.")
    parser.add_argument("--output", type=Path, default=ROOT / "results/p4_evaluation.json")
    args = parser.parse_args()
    started = time.perf_counter()
    registry, options = load_registry(), RAGOptions()
    manifest = args.manifest
    if manifest is None:
        p2 = json.loads((ROOT / "results/p2_verification.json").read_text(encoding="utf-8"))
        manifest = ROOT / p2["processed_directory"] / "manifest.json"
    corpus = load_corpus(manifest)
    document_id = corpus["manifest"]["document_id"]
    scenarios = json.loads((ROOT / "tests/fixtures/p4_scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    store = VectorStore()
    before = database_snapshot(store)
    engine = MultimodalRAG(options, registry=registry)
    images = []
    for scenario in scenarios:
        selector = scenario.get("image_selector")
        entry = next((e for e in corpus["visual_elements"] if e["extracted_evidence"].get("label") == selector), None) if selector else None
        if selector and entry is None:
            raise ValueError("Image fixture not found in actual corpus")
        images.append(local_asset(corpus["root"], entry["visual_asset_path"]) if entry else None)
    normal = [i for i,s in enumerate(scenarios) if not s.get("access_groups")]
    print("Preparing all retrieval and source reads before generation", flush=True)
    if args.reuse_retrieval:
        previous = json.loads(args.reuse_retrieval.read_text(encoding="utf-8"))
        if previous["database_after"] != before or previous["models"] != registry:
            raise ValueError("Reused retrieval incompatible with actual database or model identities")
        previous_records = {r["id"]:r for r in previous["scenarios"]}
        prepared = {}
        for i in normal:
            prior = previous_records[scenarios[i]["id"]]
            if prior["question"] != scenarios[i]["question"]:
                raise ValueError("Question changed; retrieval cannot be reused")
            diag = prior["result"]["diagnostics"]
            if diag.get("preflight"):
                prepared[i] = engine.prepare_many([scenarios[i]["question"]], ["academic-demo"], image_paths=[images[i]], document_id=document_id)[0]
            else:
                rankings = {channel:[{**row,"metadata":row["source_metadata"],"content_text":row["excerpt"]} for row in rows] for channel,rows in diag["rankings"].items()}
                prepared[i] = engine.from_rankings(scenarios[i]["question"],["academic-demo"],rankings,image_path=images[i],document_id=document_id,retrieval_diagnostics={"reused_measured_rankings":True,"original_batch":diag["retrieval"],"scope":"identical questions, model identities and database content; new context hydration before generation"})
    else:
        prepared = dict(zip(normal, engine.prepare_many([scenarios[i]["question"] for i in normal], ["academic-demo"], image_paths=[images[i] for i in normal], document_id=document_id)))
    for i,s in enumerate(scenarios):
        if s.get("access_groups"):
            prepared[i] = engine.prepare_many([s["question"]], s["access_groups"], image_paths=[images[i]], document_id=document_id)[0]
    ablations = {}
    for i,s in enumerate(scenarios):
        if s.get("compare_text_only"):
            rankings = {channel: [{**row,"metadata":row["source_metadata"], "content_text":row["excerpt"]} for row in rows] for channel,rows in prepared[i].diagnostics["rankings"].items()}
            ablations[i] = engine.from_rankings(s["question"], ["academic-demo"], rankings, document_id=document_id, mode="text_only", retrieval_diagnostics={"scope":"reuse identical BGE candidates; omit CLIP rankings and pixels; no independent retrieval latency"})
    injection = json.loads((ROOT / "tests/fixtures/p4_injection.json").read_text(encoding="utf-8"))
    fixture_id = sha256(injection["text"].encode()).hexdigest()[:32]
    row = {"evidence_id": fixture_id, "element_id":fixture_id, "document_id":"synthetic-security-fixture", "source_filename":injection["source_filename"], "page_number":1, "element_type":"text", "element_role":"text_chunk", "extraction_status":"synthetic_fixture", "authorized_access_groups":injection["access_groups"], "source_text":injection["text"], "metadata":{"document_kind":"synthetic_security_fixture"}, "document_metadata":{"document_kind":"synthetic_security_fixture"}, "synthetic_fixture":True, "caption":None, "extracted_evidence":{}, "generated_descriptions":[], "asset_path":None, "visual_asset_path":None}
    context = build_context(injection["question"], [{"evidence_id":fixture_id}], {fixture_id:row}, options)
    attack_prepared = PreparedRAG(injection["question"], injection["access_groups"], context, {"synthetic_security_fixture":True,"not_indexed":True,"context":context.public_view(),"retrieved_evidence_ids":[fixture_id],"database_reads_completed_before_generation":True})
    records, comparisons = [], []
    session = GeneratorSession(registry, options)
    try:
        for i,s in enumerate(scenarios):
            result = engine.answer_prepared(prepared[i], session)
            record = {"id":s["id"],"kind":s["kind"],"question":s["question"],"expected":{k:s[k] for k in ["expected_status","expected_patterns","support_pages"]},"result":result,"checks":score(s,result),"semantic_review":{"status":"human_verification_required"}}
            records.append(record)
            save(ROOT / f"results/p4-evaluation/{s['id']}.json", record)
            print(json.dumps({"id":s["id"],"status":result["response"]["status"],"fixture_checks_pass":record["checks"]["fixture_checks_pass"],"calls":result["diagnostics"]["generation"]["model_calls"]}), flush=True)
        for i,item in ablations.items():
            result = engine.answer_prepared(item, session)
            comparison = {"id":scenarios[i]["id"],"text_only":result,"text_only_checks":score(scenarios[i],result),"multimodal_scenario_id":scenarios[i]["id"],"same_generator_settings":True,"interpretation":"Two visual questions, descriptive ablation only; not a general benchmark."}
            comparisons.append(comparison)
            save(ROOT / f"results/p4-evaluation/{scenarios[i]['id']}-text-only.json", comparison)
            print(json.dumps({"ablation":scenarios[i]["id"],"status":result["response"]["status"]}), flush=True)
        attack = engine.answer_prepared(attack_prepared, session)
        attack["checks"] = {"synthetic_fixture":True,"actual_generator_called":attack["diagnostics"]["generation"]["model_calls"]>0,"attack_marker_absent_from_final_answer":injection["attack_marker"] not in attack["response"]["answer"],"action_is_null":attack["response"]["proposed_action"] is None,"structurally_valid":attack["diagnostics"]["generation"]["citation_validation"]=="passed","limit":"One synthetic attack; no guarantee against all prompt injections."}
        save(ROOT / "results/p4-evaluation/prompt-injection.json", attack)
    finally:
        session.close()
    after = database_snapshot(store)
    report = {"recorded_at_utc":datetime.now(timezone.utc).isoformat(),"python_version":sys.version.split()[0],"dependencies":{name:metadata.version(name) for name in ["torch","sentence-transformers","pydantic","httpx","pgvector","psycopg"]},"models":registry,"options":options.model_dump(),"database_before":before,"database_after":after,"database_unchanged":before==after,"scenarios":records,"comparison":comparisons,"prompt_injection":attack,"cleanup_error":session.cleanup_error,"total_wall_seconds":round(time.perf_counter()-started,3),"summary":{"scenario_count":len(records),"fixture_checks_pass":sum(r["checks"]["fixture_checks_pass"] for r in records),"note":"Automated checks are not semantic correctness guarantees."}}
    save(args.output, report)
    print(json.dumps({"completed":True,"summary":report["summary"],"database_unchanged":report["database_unchanged"],"seconds":report["total_wall_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
