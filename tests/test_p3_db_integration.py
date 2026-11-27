"""P3 : vraies requêtes SQL, fixtures synthétiques annulées par rollback."""
from contextlib import contextmanager
from copy import deepcopy
from uuid import uuid4

import numpy as np
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
import pytest

from maintidoc.config import load_settings
from maintidoc.db import connect
from maintidoc.indexing.store import ModelMismatchError, VectorStore
from maintidoc.indexing.vectors import content_hash

pytestmark = [pytest.mark.p3, pytest.mark.integration]


@pytest.fixture
def isolated_store():
    settings = load_settings()
    with connect(settings) as conn:
        register_vector(conn)
        conn.row_factory = dict_row
        class TransactionStore(VectorStore):
            @contextmanager
            def connection(self):
                yield conn
        store = TransactionStore(settings)
        store.initialize()
        prefix = "synthetic_" + uuid4().hex
        manifest = {"document_id": prefix, "sha256": prefix, "source_filename": "synthetic.pdf",
                    "document_version": prefix, "profile_id": "test", "document_kind": "synthetic",
                    "equipment_family": None, "authorized_access_groups": ["allowed"]}
        elements = []
        for suffix, groups in [("denied", ["restricted"]), ("allowed", ["allowed"]), ("table", ["allowed"])]:
            meta = {"element_id": prefix+suffix, "document_id": prefix, "page_number": 3,
                    "element_type": "table" if suffix == "table" else "text",
                    "element_role": "table" if suffix == "table" else "text_chunk",
                    "extraction_status": "partial" if suffix == "table" else "complete",
                    "caption": "Source synthétique", "asset_path": "synthetic/example.txt",
                    "authorized_access_groups": groups, "source_filename": "synthetic.pdf",
                    "sha256": prefix}
            elements.append({"metadata": meta, "source_text": "preuve extraite",
                             "extracted_evidence": {"fixture": True}})
        store.upsert_corpus({"manifest": manifest, "elements": elements})
        key = store.register_model({"family": "synthetic", "revision": prefix, "dimension": 1024})
        visual_key = store.register_model({"family": "synthetic-visual", "revision": prefix, "dimension": 512})
        try:
            yield store, prefix, elements, key, visual_key, conn
        finally:
            conn.rollback()


def vector(dimension, first=1, second=0):
    result = np.zeros(dimension, dtype=np.float32)
    result[0], result[1] = first, second
    return result


def insert_text(store, element, key, data):
    record = {"element_id": element["metadata"]["element_id"], "representation": "extracted_text",
              "input_sha256": content_hash(data), "text": data, "provenance": {"kind": "extracted"}}
    store.upsert_text(record, key, vector(1024) if data == "denied" else vector(1024, .9, .1))


def test_access_filter_is_applied_before_top_k_and_is_parameterized(isolated_store):
    store, doc, elements, key, _, conn = isolated_store
    insert_text(store, elements[0], key, "denied")
    insert_text(store, elements[1], key, "allowed")
    results = store.search(vector(1024), key, ["allowed"], document_id=doc, top_k=1)
    assert len(results) == 1 and results[0]["element_id"] == elements[1]["metadata"]["element_id"]
    assert store.search(vector(1024), key, ["unknown"], document_id=doc) == []
    assert store.search(vector(1024), key, ["allowed' OR 1=1 --"], document_id=doc) == []
    assert store.search(vector(1024), key, [], document_id=doc) == []


def test_upsert_idempotence_and_metadata_preservation(isolated_store):
    store, doc, elements, key, _, conn = isolated_store
    insert_text(store, elements[1], key, "allowed")
    insert_text(store, elements[1], key, "allowed")
    result = store.search(vector(1024), key, ["allowed"], document_id=doc)[0]
    assert result["metadata"]["asset_path"] == "synthetic/example.txt"
    assert result["source_filename"] == "synthetic.pdf"
    assert result["page_number"] == 3
    assert store.counts(doc)["text_vectors"] == 1


def test_partial_tables_remain_partial_and_distinct_representations_are_deduplicated(isolated_store):
    store, doc, elements, key, _, conn = isolated_store
    table = elements[2]
    for representation in ["extracted_table", "generated_description"]:
        store.upsert_text({"element_id": table["metadata"]["element_id"], "representation": representation,
                           "input_sha256": content_hash(representation), "text": representation,
                           "provenance": {"kind": representation}}, key, vector(1024))
    results = store.search(vector(1024), key, ["allowed"], document_id=doc, element_type="table")
    assert len(results) == 1
    assert results[0]["extraction_status"] == "partial"
    assert store.counts(doc)["text_vectors"] == 2


def test_model_version_compatibility_and_no_cross_space_search(isolated_store):
    store, doc, elements, key, _, conn = isolated_store
    insert_text(store, elements[1], key, "allowed")
    other_key = store.register_model({"family": "synthetic", "revision": "different-"+doc, "dimension": 1024})
    assert other_key != key
    assert store.search(vector(1024), other_key, ["allowed"], document_id=doc) == []
    with pytest.raises(ModelMismatchError):
        store.assert_model(key, 512)
    with pytest.raises(ModelMismatchError):
        store.search(vector(1024), "unknown-model-key", ["allowed"], document_id=doc)


def test_visual_retrieval_dimension_and_access_filter(isolated_store):
    store, doc, elements, _, key, conn = isolated_store
    entry = {**elements[1], "visual_asset_sha256": "synthetic-sha", "visual_asset_path": "synthetic/image.png"}
    store.upsert_visual(entry, key, vector(512))
    results = store.search(vector(512), key, ["allowed"], kind="visual", document_id=doc)
    assert len(results) == 1 and abs(results[0]["score"]-1) < 1e-6
    assert store.search(vector(512), key, ["restricted"], kind="visual", document_id=doc) == []
    with pytest.raises(ValueError):
        store.search(vector(1024), key, ["allowed"], kind="visual", document_id=doc)


def test_production_data_persists_across_fresh_connections():
    from maintidoc.config import PROJECT_ROOT
    import json
    manifest = json.loads((PROJECT_ROOT / "results/p2_verification.json").read_text(encoding="utf-8"))
    document_id = manifest["document"]["document_id"]
    first = VectorStore().counts(document_id)
    second = VectorStore().counts(document_id)
    assert first == second
    assert first["text_vectors"] > 0 and first["visual_vectors"] > 0
