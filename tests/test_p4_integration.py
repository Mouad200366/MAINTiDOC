"""P4 : base réelle en lecture seule et une exécution multimodale complète."""
import json
from pathlib import Path

import pytest

from maintidoc.config import PROJECT_ROOT
from maintidoc.indexing.embeddings import load_registry
from maintidoc.indexing.store import VectorStore
from maintidoc.rag.pipeline import MultimodalRAG
from maintidoc.rag.repository import EvidenceRepository
from maintidoc.rag.schemas import RAGAnswer

pytestmark = [pytest.mark.p4, pytest.mark.integration]


@pytest.fixture(scope="module")
def actual():
    registry = load_registry()
    store = VectorStore()
    with store.connection() as conn:
        doc = conn.execute("SELECT document_id FROM maintidoc.documents ORDER BY document_id LIMIT 1").fetchone()
    assert doc is not None, "Le corpus P3 doit être indexé."
    return registry, store, doc["document_id"]


def test_real_database_hydration_enforces_access_and_preserves_partial(actual):
    registry, store, doc = actual
    repository = EvidenceRepository(registry, store)
    with store.connection() as conn:
        ids = [r["element_id"] for r in conn.execute("SELECT element_id FROM maintidoc.elements WHERE document_id=%s", (doc,))]
    assert repository.visible_count(["unauthorized-demo"], doc) == 0
    assert repository.hydrate(ids, ["unauthorized-demo"]) == {}
    rows = repository.hydrate(ids, ["academic-demo"])
    tables = [row for row in rows.values() if row["element_type"] == "table"]
    assert len(tables) == 3
    assert all(row["extraction_status"] == "partial" for row in tables)
    assert all(repository.asset(row).is_file() for row in tables)


def test_real_unauthorized_rag_has_no_model_calls_or_source_identifiers(actual):
    registry, store, doc = actual
    result = MultimodalRAG(registry=registry).ask("Présente le document accessible.", ["unauthorized-demo"], document_id=doc)
    assert result["response"]["status"] == "insufficient_evidence"
    assert result["response"]["citations"] == []
    assert result["diagnostics"]["retrieved_evidence_ids"] == []
    assert result["diagnostics"]["generation"]["model_calls"] == 0


@pytest.mark.real_models
def test_real_multimodal_rag_executes_with_original_crop_and_valid_sources(actual):
    registry, store, doc = actual
    def snapshot():
        with store.connection() as conn:
            return [dict(r) for r in conn.execute("SELECT vector_id,md5(embedding::text) AS digest FROM maintidoc.text_vectors UNION ALL SELECT vector_id,md5(embedding::text) AS digest FROM maintidoc.visual_vectors ORDER BY vector_id")]
    before = snapshot()
    result = MultimodalRAG(registry=registry).ask(
        "Décris les blocs et les flèches de la Figure 1 en citant la source visible.",
        ["academic-demo"], document_id=doc)
    response, diag = result["response"], result["diagnostics"]
    RAGAnswer.model_validate(response)
    assert diag["database_reads_completed_before_generation"]
    assert diag["context"]["image_count"] == 1
    assert diag["generation"]["original_images_supplied"] == 1
    assert 1 <= diag["generation"]["model_calls"] <= 2
    assert diag["generation"]["citation_validation"] == "passed"
    assert response["status"] == "answered" and response["citations"]
    selected = diag["context"]["selected_evidence_ids"]
    for citation in response["citations"]:
        assert citation["evidence_id"] in selected
        assert citation["document_name"] == "attention is all you need.pdf"
        assert citation["page_number"] >= 1
        assert citation["asset_path"] is None or not Path(citation["asset_path"]).is_absolute()
    assert response["proposed_action"] is None
    assert before == snapshot()
    (PROJECT_ROOT / "results/p4_integration_execution.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
