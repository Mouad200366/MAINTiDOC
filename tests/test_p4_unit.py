"""P4 : tests synthétiques sans inférence, réseau ni connexion SQL."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json

from PIL import Image
from pydantic import ValidationError
import pytest

from maintidoc.rag import generation as generation_module
from maintidoc.rag import pipeline as pipeline_module
from maintidoc.rag.context import ContextPack, build_context
from maintidoc.rag.fusion import reciprocal_rank_fusion, select_evidence
from maintidoc.rag.generation import CitationValidationError, GeneratorSession, resolve_citations
from maintidoc.rag.pipeline import MultimodalRAG
from maintidoc.rag.schemas import AnswerDraft, RAGOptions, generation_schema

pytestmark = pytest.mark.p4


def identifier(text):
    return sha256(text.encode()).hexdigest()[:32]


@pytest.fixture
def evidence(tmp_path):
    eid = identifier("synthetic-source")
    image = tmp_path / "source.png"
    Image.new("RGB", (900, 600), "white").save(image)
    return {
        "evidence_id": eid, "element_id": eid, "document_id": "synthetic-document",
        "source_filename": "synthetic.pdf", "fingerprint": "a"*64,
        "document_metadata": {"profile_id": "synthetic-profile"},
        "page_number": 3, "element_type": "table", "element_role": "table",
        "extraction_status": "partial", "caption": "Table 1: Synthetic table.",
        "asset_path": "tables/source.json", "visual_asset_path": "tables/source.png",
        "source_text": "Synthetic primary evidence; no equipment specification.",
        "authorized_access_groups": ["allowed"], "metadata": {"document_kind": "synthetic"},
        "generated_descriptions": [{"output": {"description_fr": "Secondary synthetic description.",
                                                "uncertainties": []}}],
        "extracted_evidence": {
            "label": "Table 1",
            "grid": {"column_headers": ["Name", "Value"], "rows": [["alpha", "1"], ["beta", None]],
                     "row_roles": ["data", "data"], "merged_cells": []}},
        "_test_image": image,
    }


def context_for(item, *, with_image=True, options=None, mode="multimodal"):
    eid = item["evidence_id"]
    return build_context("Décris le Tableau 1.", [{"evidence_id": eid}], {eid: item},
                         options or RAGOptions(), mode=mode,
                         asset_loader=lambda evidence: evidence["_test_image"] if with_image else None)


def draft_for(eid, **changes):
    value = {"status": "answered", "answer": "Une preuve synthétique est disponible.",
             "citations": [{"evidence_id": eid, "claim": "Une preuve synthétique est disponible.",
                            "claim_type": "documented_fact", "source_quote": "Synthetic primary evidence; no equipment specification."}],
             "uncertainties": [], "clarification_question": None, "proposed_action": None}
    value.update(changes)
    return value


def test_rrf_uses_ranks_not_incompatible_similarities():
    ranks = {"text": [{"element_id": "a", "rank": 1, "score": -.9},
                       {"element_id": "b", "rank": 2, "score": .99}],
             "visual": [{"element_id": "a", "rank": 1, "score": -999},
                        {"element_id": "b", "rank": 2, "score": 999}]}
    result = reciprocal_rank_fusion(ranks)
    assert result[0]["evidence_id"] == "a"
    assert result[0]["rrf_score"] == pytest.approx(2/61)
    assert len(result[0]["contributors"]) == 2


def test_rrf_deduplicates_source_relationships_per_channel():
    result = reciprocal_rank_fusion({
        "visual": [{"element_id": "child", "rank": 1}, {"element_id": "parent", "rank": 2}],
        "text": [{"element_id": "parent", "rank": 3}],
    }, aliases={"child": "parent"})
    assert len(result) == 1
    assert result[0]["rrf_score"] == pytest.approx(1/61+1/63)
    assert result[0]["contributors"][0]["original_element_id"] == "child"


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_rrf_k(k):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({}, k)


def test_context_retains_partial_status_secondary_provenance_and_original_image(evidence):
    context = context_for(evidence)
    record = context.records[0]
    assert record["extraction_status"] == "partial"
    assert record["available_structured_rows"]["rows"][1]["cells"]["Value"] is None
    assert record["generated_secondary_descriptions"][0]["provenance"] == "generated_secondary_unverified"
    assert record["original_image_supplied"]
    assert context.image_info[0]["role"] == "original_source_crop"
    assert max(context.image_info[0]["prepared_size"]) == 512
    assert str(evidence["_test_image"]) not in json.dumps(context.public_view())


def test_context_bounds_and_omits_without_inventing(evidence):
    item = deepcopy(evidence)
    item["source_text"] = "synthetic source " * 2000
    item["generated_descriptions"][0]["output"]["description_fr"] = "secondary " * 500
    context = context_for(item, options=RAGOptions(max_context_chars=1800))
    assert context.context_chars <= 1800
    assert set(context.bindings) <= {item["evidence_id"]}
    assert context.warnings


def test_text_only_context_has_no_images(evidence):
    context = context_for(evidence, mode="text_only")
    assert not context.images
    assert context.records[0]["original_image_supplied"] is False


def test_identical_user_and_source_image_is_not_attached_twice(evidence):
    eid = evidence["evidence_id"]
    context = build_context("Interprète cette image.", [{"evidence_id": eid}], {eid:evidence},
                            RAGOptions(max_images=2), image_path=evidence["_test_image"],
                            asset_loader=lambda _: evidence["_test_image"])
    assert len(context.images) == 1
    assert context.image_info[0]["evidence_id"] == eid


def test_metadata_resolved_from_trusted_application_rows(evidence):
    context = context_for(evidence)
    draft = AnswerDraft.model_validate(draft_for(evidence["evidence_id"]))
    resolved = resolve_citations(draft, context, ["allowed"])
    citation = resolved.citations[0]
    assert citation.document_name == "synthetic.pdf"
    assert citation.page_number == 3
    assert citation.extraction_status == "partial"
    assert "data/processed/" in citation.asset_path
    assert any("partiellement" in message for message in resolved.uncertainties)


def test_model_cannot_supply_trusted_citation_metadata(evidence):
    value = draft_for(evidence["evidence_id"])
    value["citations"][0]["page_number"] = 999
    with pytest.raises(ValidationError):
        AnswerDraft.model_validate(value)


@pytest.mark.parametrize("case", ["fabricated", "unauthorized", "unretrieved_page"])
def test_invalid_citations_are_rejected(evidence, case):
    context = context_for(evidence)
    value = draft_for(evidence["evidence_id"])
    groups = ["allowed"]
    if case == "fabricated":
        value["citations"][0]["evidence_id"] = identifier("not-selected")
    elif case == "unauthorized":
        groups = ["other"]
    else:
        value["answer"] = "Le résultat figure page 999."
    with pytest.raises(CitationValidationError):
        resolve_citations(AnswerDraft.model_validate(value), context, groups)


def test_visual_claim_requires_original_source_image(evidence):
    value = draft_for(evidence["evidence_id"])
    value["citations"][0]["claim_type"] = "visual_observation"
    context = context_for(evidence, with_image=False)
    with pytest.raises(CitationValidationError):
        resolve_citations(AnswerDraft.model_validate(value), context, ["allowed"])


@pytest.mark.parametrize("change", [
    {"proposed_action": {"command": "synthetic-control"}},
    {"status": "answered", "citations": []},
    {"status": "needs_clarification", "clarification_question": None},
])
def test_response_contract_rejects_actions_and_inconsistent_states(evidence, change):
    with pytest.raises(ValidationError):
        AnswerDraft.model_validate(draft_for(evidence["evidence_id"], **change))


def test_structural_validation_is_not_semantic_entailment(evidence):
    value = draft_for(evidence["evidence_id"], answer="Une affirmation non étayée est formulée.")
    value["citations"][0]["claim"] = "La source prouverait une température non documentée."
    result = resolve_citations(AnswerDraft.model_validate(value), context_for(evidence), ["allowed"])
    # Ce passage illustre explicitement la limite : ID valide != preuve sémantique.
    assert result.citations[0].evidence_id == evidence["evidence_id"]


def test_ollama_schema_avoids_large_repetition_grammar_but_keeps_id_enum():
    schema = generation_schema(["actual-id"])
    text = json.dumps(schema)
    assert "maxLength" not in text
    assert schema["$defs"]["DraftCitation"]["properties"]["evidence_id"]["enum"] == ["actual-id"]
    assert "max_length" in repr(AnswerDraft.model_fields["answer"].metadata)


class FakeMonitor:
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def evidence(self):
        return {"measurement": "mock_not_measured", "wall_seconds": 0}


class FakeClient:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []
        self.unloaded = False
    def verify_identity(self, model):
        pass
    def require_exclusive(self, name):
        pass
    def request(self, endpoint, payload):
        self.calls.append(payload)
        value = next(self.outputs)
        if isinstance(value, Exception):
            raise value
        return {"model": "synthetic-qwen", "message": {"content": value},
                "done_reason": "stop", "prompt_eval_count": 100, "eval_count": 40}
    def unload(self, name, embedding=False):
        self.unloaded = True
    def close(self):
        pass


@pytest.fixture(autouse=True)
def mock_resource_measurement(monkeypatch):
    monkeypatch.setattr(generation_module, "ResourceMonitor", FakeMonitor)
    monkeypatch.setattr(pipeline_module, "ResourceMonitor", FakeMonitor)


def test_bounded_repair_rejects_forged_id_then_accepts_real_one(evidence):
    invalid = draft_for(identifier("forged"))
    valid = draft_for(evidence["evidence_id"])
    client = FakeClient([json.dumps(invalid), json.dumps(valid)])
    registry = {"qwen": {"identifier": "synthetic-qwen", "digest": "synthetic"}}
    with GeneratorSession(registry, RAGOptions(), client) as session:
        answer, diagnostics = session.generate(context_for(evidence), ["allowed"])
    assert len(client.calls) == 2
    assert diagnostics["attempts"][0]["validation"] == "rejected"
    assert answer.citations[0].evidence_id == evidence["evidence_id"]
    assert client.unloaded
    assert client.calls[0]["messages"][-1]["images"]


@pytest.mark.parametrize("bad", ["not-json", json.dumps({"answer":"missing fields"})])
def test_malformed_outputs_get_safe_fallback(evidence, bad):
    client = FakeClient([bad, bad])
    registry = {"qwen": {"identifier": "synthetic-qwen", "digest": "synthetic"}}
    with GeneratorSession(registry, RAGOptions(), client) as session:
        answer, diagnostics = session.generate(context_for(evidence), ["allowed"])
    assert answer.status == "insufficient_evidence" and not answer.citations
    assert len(client.calls) == 2
    assert diagnostics["citation_validation"] == "safe_fallback"


def test_model_error_is_bounded_and_does_not_invent_answer(evidence):
    client = FakeClient([TimeoutError("synthetic timeout")])
    registry = {"qwen": {"identifier": "synthetic-qwen", "digest": "synthetic"}}
    with GeneratorSession(registry, RAGOptions(), client) as session:
        answer, diagnostics = session.generate(context_for(evidence), ["allowed"])
    assert answer.status == "insufficient_evidence"
    assert len(client.calls) == 1
    assert diagnostics["attempts"][0]["error_type"] == "TimeoutError"


def test_no_context_does_not_call_model():
    context = ContextPack("question", "multimodal", [], {}, [], [], [], 0)
    client = FakeClient([])
    registry = {"qwen": {"identifier": "synthetic-qwen", "digest": "synthetic"}}
    with GeneratorSession(registry, RAGOptions(), client) as session:
        answer, diagnostics = session.generate(context, ["allowed"])
    assert answer.status == "insufficient_evidence"
    assert not client.calls and diagnostics["model_calls"] == 0


class FakeRepository:
    def __init__(self, evidence):
        self.evidence = evidence
        self.hydrated = False
    def visible_count(self, groups, document_id=None):
        return int("allowed" in groups)
    def aliases(self, groups, document_id=None):
        return {}
    def hydrate(self, ids, groups):
        self.hydrated = True
        return {self.evidence["evidence_id"]: self.evidence} if "allowed" in groups else {}
    def asset(self, item):
        return item["_test_image"]


class FakeRetriever:
    store = None
    def __init__(self, evidence):
        self.evidence = evidence
        self.calls = 0
    def rankings_many(self, questions, groups, **kwargs):
        self.calls += 1
        e = self.evidence
        row = {"element_id": e["evidence_id"], "rank": 1, "score": .5, "metadata": {
            "asset_path": e["asset_path"]}, "content_text": e["source_text"],
            "page_number": e["page_number"], "element_type": e["element_type"],
            "element_role": e["element_role"], "caption": e["caption"],
            "source_filename": e["source_filename"], "fingerprint": e["fingerprint"]}
        return [{"text":[row],"table":[row],"visual":[row],"image":[]} for _ in questions], {}


def test_unauthorized_preflight_exposes_no_evidence_and_calls_no_encoder(evidence):
    retriever, repository = FakeRetriever(evidence), FakeRepository(evidence)
    engine = MultimodalRAG(registry={}, retriever=retriever, repository=repository)
    result = engine.ask("Question documentaire.", ["denied"])
    assert result["response"]["status"] == "insufficient_evidence"
    assert result["diagnostics"]["retrieved_evidence_ids"] == []
    assert retriever.calls == 0
    assert result["diagnostics"]["generation"]["model_calls"] == 0


def test_ambiguous_visual_question_requests_clarification_without_guessing(evidence):
    retriever, repository = FakeRetriever(evidence), FakeRepository(evidence)
    engine = MultimodalRAG(registry={"qwen":{}}, retriever=retriever, repository=repository)
    result = engine.ask("Interprète ce schéma.", ["allowed"])
    assert result["response"]["status"] == "needs_clarification"
    assert result["response"]["clarification_question"]
    assert retriever.calls == 0


def test_context_hydration_finishes_before_generator_is_called(evidence):
    repository = FakeRepository(evidence)
    engine = MultimodalRAG(registry={"qwen":{}}, retriever=FakeRetriever(evidence), repository=repository)
    prepared = engine.prepare_many(["Interprète le Tableau 1."], ["allowed"])[0]
    class Session:
        cleanup_error = None
        def generate(self, context, groups):
            assert repository.hydrated
            assert context.bindings
            answer = resolve_citations(AnswerDraft.model_validate(draft_for(evidence["evidence_id"])),
                                       context, groups)
            return answer, {"model_calls":1,"citation_validation":"passed","semantic_support":"not_guaranteed"}
    result = engine.answer_prepared(prepared, Session())
    assert result["response"]["status"] == "answered"


def test_abstention_cannot_publish_uncited_facts(evidence):
    context = context_for(evidence)
    draft = AnswerDraft(status="insufficient_evidence", answer="Une affirmation non citée.", citations=[], uncertainties=["Manque de preuve"], clarification_question=None, proposed_action=None)
    response = resolve_citations(draft, context, ["allowed"])
    assert response.answer != draft.answer
    assert response.status == "insufficient_evidence"
    assert response.uncertainties == ["Manque de preuve"]


def test_vision_context_reserves_space_for_image_and_generation(evidence):
    evidence["source_text"] = "Texte extrait sans instruction. " * 1000
    context = context_for(evidence, options=RAGOptions(max_context_chars=7200))
    assert context.context_chars <= 4200


def test_invalid_page_in_claim_is_rejected(evidence):
    context = context_for(evidence)
    draft = AnswerDraft.model_validate(draft_for(evidence["evidence_id"]))
    draft.citations[0].claim = "Le résultat figure page 999."
    with pytest.raises(CitationValidationError, match="unretrieved_page"):
        resolve_citations(draft, context, ["allowed"])
