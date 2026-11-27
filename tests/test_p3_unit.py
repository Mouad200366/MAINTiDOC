"""P3 : tests peu coûteux, encodeurs et service Ollama simulés."""
from copy import deepcopy
import json

import httpx
import numpy as np
import pytest

from maintidoc.indexing import embeddings as embedding_module
from maintidoc.indexing import retrieval as retrieval_module
from maintidoc.indexing.descriptions import QwenDescriber, validate_description
from maintidoc.indexing.embeddings import (
    BGEEncoder, OllamaClient, bge_identity, load_registry, verify_local_files, visual_identity,
)
from maintidoc.indexing.store import ModelMismatchError
from maintidoc.indexing.vectors import content_hash, preprocess_text, validate_vector

pytestmark = pytest.mark.p3


@pytest.fixture
def registry():
    return {
        "bge": {"identifier": "bge-m3:latest", "digest": "synthetic-bge"},
        "qwen": {"identifier": "qwen3-vl:4b-instruct-q4_K_M", "digest": "synthetic-qwen"},
        "clip_image": {"identifier": "sentence-transformers/clip-ViT-B-32", "revision": "synthetic-image"},
        "clip_text": {"identifier": "sentence-transformers/clip-ViT-B-32-multilingual-v1", "revision": "synthetic-text"},
        "sentence_transformers_version": "synthetic", "library_versions": {},
    }


@pytest.mark.parametrize("dimension", [512, 1024])
def test_real_vector_validation_contract(dimension):
    vector = validate_vector(np.arange(1, dimension+1), dimension)
    assert vector.shape == (dimension,)
    assert np.isfinite(vector).all()
    assert abs(float(np.linalg.norm(vector))-1) < 1e-6


@pytest.mark.parametrize("bad", [np.zeros(512), np.full(512, np.nan),
                                  np.full(512, np.inf), np.ones(511), np.ones((1, 512))])
def test_reject_invalid_vectors(bad):
    with pytest.raises(ValueError):
        validate_vector(bad, 512)


def test_same_text_preprocessing_without_instructions():
    assert preprocess_text("  dimension = 512\n") == "dimension = 512"
    with pytest.raises(ValueError):
        preprocess_text(" ")


def test_incompatible_revisions_have_separate_spaces(registry):
    changed = deepcopy(registry)
    changed["bge"]["digest"] = "different"
    assert content_hash(bge_identity(changed)) != content_hash(bge_identity(registry))
    changed = deepcopy(registry)
    changed["clip_text"]["revision"] = "different"
    assert content_hash(visual_identity(changed)) != content_hash(visual_identity(registry))


def test_registry_rejects_incompatible_libraries(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"library_versions": {"sentence-transformers": "0.synthetic"}}))
    with pytest.raises(ModelMismatchError):
        load_registry(path)


def test_local_model_fingerprints_detect_tampering(tmp_path):
    path = tmp_path / "weights.safetensors"
    path.write_bytes(b"synthetic-weights")
    item = {"files": [{"path": path.name, "bytes": path.stat().st_size,
                       "sha256": content_hash(path.read_bytes())}]}
    verify_local_files(tmp_path, item)
    path.write_bytes(b"changed-weights!")
    with pytest.raises(ModelMismatchError):
        verify_local_files(tmp_path, item)


def make_client(registry, *, truncated=False, wrong_digest=False):
    state = {"generations": 0, "embeddings": 0, "payloads": [], "loaded": None}
    def handle(request):
        path = request.url.path
        payload = json.loads(request.content) if request.content else {}
        state["payloads"].append((path, payload))
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": model["identifier"], "digest": "wrong" if wrong_digest else model["digest"]}
                for model in [registry["bge"], registry["qwen"]]
            ]})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": [] if state["loaded"] is None else
                                            [{"name": state["loaded"], "size_vram": 123}]})
        if path == "/api/embed":
            if payload.get("keep_alive") == 0:
                state["loaded"] = None
                return httpx.Response(200, json={"embeddings": []})
            state["embeddings"] += 1
            state["loaded"] = registry["bge"]["identifier"]
            return httpx.Response(200, json={"embeddings": [[1.0]*1024 for _ in payload["input"]]})
        if path == "/api/chat":
            if not payload["messages"]:
                state["loaded"] = None
                return httpx.Response(200, json={"done": True})
            state["generations"] += 1
            state["loaded"] = registry["qwen"]["identifier"]
            output = {"description_fr": "Un schéma synthétique relie deux blocs visibles.",
                      "visible_labels": ["A", "B"], "uncertainties": []}
            return httpx.Response(200, json={"message": {"content": json.dumps(output)},
                                            "done": True, "done_reason": "length" if truncated else "stop",
                                            "eval_count": 40})
        raise AssertionError(path)
    return OllamaClient(transport=httpx.MockTransport(handle)), state


def test_bge_api_and_dimensions(registry):
    client, state = make_client(registry)
    encoder = BGEEncoder(registry, client)
    result = encoder.encode(["  une requête française  ", "preuve extraite"])
    assert len(result) == 2 and all(v.shape == (1024,) for v in result)
    payload = next(body for path, body in state["payloads"] if path == "/api/embed")
    assert payload["truncate"] is False
    assert payload["input"] == ["une requête française", "preuve extraite"]
    assert payload["options"]["num_ctx"] == 8192
    encoder.close()
    assert state["loaded"] is None


def test_ollama_digest_guard(registry):
    client, state = make_client(registry, wrong_digest=True)
    with pytest.raises(ModelMismatchError):
        BGEEncoder(registry, client)
    assert state["embeddings"] == 0
    client.close()


def test_async_model_unload_waits(monkeypatch):
    client = OllamaClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})))
    names = iter([[{"name": "synthetic"}], [{"name": "synthetic"}], []])
    monkeypatch.setattr(client, "active_models", lambda: next(names))
    sleeps = []
    monkeypatch.setattr(embedding_module.time, "sleep", lambda seconds: sleeps.append(seconds))
    client.unload("synthetic", embedding=True)
    assert len(sleeps) == 2
    client.close()


def test_description_cache_avoids_second_generation(tmp_path, registry):
    asset = tmp_path / "synthetic.png"
    asset.write_bytes(b"synthetic image fixture")
    client, state = make_client(registry)
    describer = QwenDescriber(registry, client)
    first, cached = describer.describe(asset, tmp_path / "cache")
    assert not cached
    second, cached = describer.describe(asset, tmp_path / "cache")
    assert cached and first == second
    assert state["generations"] == 1
    assert describer.generated == 1 and describer.cache_hits == 1
    describer.close()
    assert state["loaded"] is None


def test_description_cache_key_depends_on_asset_model_and_prompt(tmp_path, registry):
    asset = tmp_path / "synthetic.png"
    asset.write_bytes(b"one")
    client, state = make_client(registry)
    describer = QwenDescriber(registry, client)
    first, _ = describer.describe(asset, tmp_path / "cache")
    asset.write_bytes(b"two")
    second, _ = describer.describe(asset, tmp_path / "cache")
    describer.prompt_sha256 = "synthetic-new-prompt"
    third, _ = describer.describe(asset, tmp_path / "cache")
    assert len({first["cache_key"], second["cache_key"], third["cache_key"]}) == 3
    assert state["generations"] == 3
    describer.close()


def test_truncated_description_is_not_cached(tmp_path, registry):
    asset = tmp_path / "synthetic.png"
    asset.write_bytes(b"fixture")
    client, state = make_client(registry, truncated=True)
    describer = QwenDescriber(registry, client)
    with pytest.raises(RuntimeError, match="tronquée"):
        describer.describe(asset, tmp_path / "cache")
    assert not list((tmp_path / "cache").glob("*.json"))
    describer.close()
    assert state["loaded"] is None


@pytest.mark.parametrize("output", [{}, {"description_fr": "", "visible_labels": [], "uncertainties": []}])
def test_invalid_description_schema(output):
    with pytest.raises(ValueError):
        validate_description(output)


def test_retrieval_routes_modes_and_preserves_access_groups(monkeypatch, registry):
    class FakeEncoder:
        closed = 0
        def __init__(self, registry, kind=None):
            self.kind = kind
        def encode(self, inputs):
            return [np.ones(1024 if self.kind is None else 512)]
        def close(self):
            FakeEncoder.closed += 1
    class FakeStore:
        def __init__(self):
            self.calls = []
        def search(self, vector, key, groups, **kwargs):
            self.calls.append((vector.shape, key, groups, kwargs))
            return []
    monkeypatch.setattr(retrieval_module, "BGEEncoder", FakeEncoder)
    monkeypatch.setattr(retrieval_module, "ClipEncoder", FakeEncoder)
    store = FakeStore()
    retriever = retrieval_module.Retriever(registry, store)
    retriever.text("texte", ["allowed"], top_k=3)
    retriever.table("tableau", ["allowed"])
    retriever.text_to_image("schéma", ["allowed"])
    retriever.image_to_image("synthetic.png", ["allowed"])
    assert [call[0] for call in store.calls] == [(1024,), (1024,), (512,), (512,)]
    assert store.calls[1][3]["element_type"] == "table"
    assert all(call[2] == ["allowed"] for call in store.calls)
    assert FakeEncoder.closed == 4


def test_pgvector_adapter_object_is_validated():
    from pgvector import Vector
    value = Vector([1.0]*1024)
    result = validate_vector(value, 1024)
    assert result.shape == (1024,)
    assert abs(float(np.linalg.norm(result))-1) < 1e-6
