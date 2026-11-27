"""Indexation P3 par étapes séquentielles avec reprise idempotente."""
from pathlib import Path
import json
import time

from maintidoc.config import PROJECT_ROOT
from .corpus import load_corpus, local_asset, text_representations
from .descriptions import QwenDescriber
from .embeddings import BGEEncoder, ClipEncoder, bge_identity, description_identity, load_registry, visual_identity
from .resources import ResourceMonitor
from .store import VectorStore
from .vectors import content_hash, preprocess_text


def index_manifest(manifest_path, registry=None, store=None, progress=None):
    registry = registry or load_registry()
    store = store or VectorStore()
    progress = progress or (lambda value: None)
    started = time.perf_counter()
    corpus = load_corpus(manifest_path)
    store.initialize()
    store.upsert_corpus(corpus)
    keys = {
        "text": store.register_model(bge_identity(registry)),
        "visual": store.register_model(visual_identity(registry)),
        "description": store.register_model(description_identity(registry)),
    }
    evidence = {
        "document_id": corpus["manifest"]["document_id"],
        "document_fingerprint": corpus["manifest"]["sha256"],
        "model_keys": keys, "skipped_redundant_images": corpus["skipped_redundant_images"],
        "stages": {}, "errors": [],
    }
    output_root = PROJECT_ROOT / "data/indexed" / corpus["manifest"]["sha256"][:16] / content_hash(keys)[:16]
    output_root.mkdir(parents=True, exist_ok=True)
    def save():
        (output_root / "indexing.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        descriptions = {}
        describer = QwenDescriber(registry)
        try:
            with ResourceMonitor() as monitor:
                for entry in corpus["visual_elements"]:
                    meta = entry["metadata"]
                    description, cached = describer.describe(
                        local_asset(corpus["root"], entry["visual_asset_path"]),
                        PROJECT_ROOT / "data/cache/descriptions")
                    descriptions[meta["element_id"]] = description
                    progress({"stage": "qwen_descriptions", "page": meta["page_number"],
                              "element_role": meta["element_role"], "cached": cached})
            runtime = describer.runtime_samples
        finally:
            describer.close()
        # Libérer Qwen avant d'ouvrir les connexions d'écriture (RAM/WSL limitées).
        for element_id, description in descriptions.items():
            store.upsert_description(element_id, description)
        evidence["stages"]["qwen"] = {
            "generated": describer.generated, "cache_hits": describer.cache_hits,
            "resources": monitor.evidence(), "runtime_samples": runtime,
        }
        evidence["description_samples"] = [
            {"element_id": entry["metadata"]["element_id"], "page_number": entry["metadata"]["page_number"],
             "caption_original": entry["metadata"]["caption"],
             "extraction_status": entry["metadata"]["extraction_status"],
             "generated_description": descriptions[entry["metadata"]["element_id"]]["output"]}
            for entry in corpus["visual_elements"]
        ]
        (output_root / "descriptions.jsonl").write_text(
            "".join(json.dumps({"element_id": eid, **description}, ensure_ascii=False) + "\n"
                    for eid, description in descriptions.items()), encoding="utf-8")
        save()
        records = text_representations(corpus, descriptions)
        missing = []
        for record in records:
            record["text"] = preprocess_text(record["text"])
            record["input_sha256"] = content_hash(record["text"])
            vid = store.vector_id(record["element_id"], keys["text"], record["representation"])
            if not store.is_cached("text", vid, record["input_sha256"]):
                missing.append(record)
        encoder = None
        try:
            with ResourceMonitor() as monitor:
                if missing:
                    encoder = BGEEncoder(registry)
                    for start in range(0, len(missing), 2):
                        batch = missing[start:start+2]
                        vectors = encoder.encode([record["text"] for record in batch])
                        for record, vector in zip(batch, vectors):
                            store.upsert_text(record, keys["text"], vector)
                        progress({"stage": "bge_embeddings", "completed": min(start+2, len(missing)),
                                  "total": len(missing)})
            evidence["stages"]["bge"] = {
                "generated_vectors": len(missing), "cached_vectors": len(records)-len(missing),
                "dimension": 1024, "api_calls": encoder.calls if encoder else 0,
                "cpu_fallbacks": encoder.cpu_fallbacks if encoder else [],
                "runtime_samples": encoder.runtime_samples if encoder else [],
                "resources": monitor.evidence(),
            }
        finally:
            if encoder:
                encoder.close()
        save()
        missing_visual = [
            entry for entry in corpus["visual_elements"] if not store.is_cached(
                "visual", store.vector_id(entry["metadata"]["element_id"], keys["visual"], "visual"),
                entry["visual_asset_sha256"])
        ]
        clip = None
        try:
            with ResourceMonitor() as monitor:
                if missing_visual:
                    clip = ClipEncoder(registry, "image")
                    for index, entry in enumerate(missing_visual, 1):
                        vector = clip.encode([local_asset(corpus["root"], entry["visual_asset_path"])])[0]
                        store.upsert_visual(entry, keys["visual"], vector)
                        progress({"stage": "clip_embeddings", "completed": index, "total": len(missing_visual)})
            evidence["stages"]["clip_image"] = {
                "generated_vectors": len(missing_visual),
                "cached_vectors": len(corpus["visual_elements"]) - len(missing_visual),
                "dimension": 512, "resources": monitor.evidence(),
                "runtime": clip.evidence() if clip else {"device": "not_loaded_cache_reused"},
            }
        finally:
            if clip:
                clip.close()
        evidence["database_counts"] = store.counts(corpus["manifest"]["document_id"])
        evidence["status"] = "passed"
    except Exception as exc:
        evidence["status"] = "failed"
        evidence["errors"].append({"error_type": type(exc).__name__})
        raise
    finally:
        evidence["total_seconds"] = round(time.perf_counter()-started, 3)
        evidence["output_directory"] = output_root.relative_to(PROJECT_ROOT).as_posix()
        save()
    return evidence
