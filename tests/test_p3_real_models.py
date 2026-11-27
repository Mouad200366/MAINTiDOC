"""P3 : modèles locaux réels, sans téléchargement implicite ni nouvelle description."""
import json
from pathlib import Path

import numpy as np
import pytest

from maintidoc.config import PROJECT_ROOT
from maintidoc.indexing.corpus import load_corpus, local_asset
from maintidoc.indexing.descriptions import QwenDescriber
from maintidoc.indexing.embeddings import BGEEncoder, ClipEncoder, load_registry
from maintidoc.indexing.pipeline import index_manifest

pytestmark = [pytest.mark.p3, pytest.mark.integration, pytest.mark.real_models]


@pytest.fixture(scope="module")
def actual():
    if not (PROJECT_ROOT / "config/models.json").is_file():
        pytest.skip("Préparer explicitement les modèles P3 avant ces tests.")
    registry = load_registry()
    p2 = json.loads((PROJECT_ROOT / "results/p2_verification.json").read_text(encoding="utf-8"))
    path = PROJECT_ROOT / p2["processed_directory"] / "manifest.json"
    return registry, load_corpus(path)


def test_real_bge_dimension_finiteness_and_normalization(actual):
    registry, corpus = actual
    encoder = BGEEncoder(registry)
    try:
        vectors = encoder.encode(["Combien de couches contient l'encodeur du Transformer ?"])
        assert len(vectors[0]) == 1024
        assert np.isfinite(vectors[0]).all()
        assert abs(np.linalg.norm(vectors[0])-1) < 1e-5
    finally:
        encoder.close()


def test_real_clip_image_and_french_encoders_share_512_dimensions(actual):
    registry, corpus = actual
    vectors = []
    for kind in ["image", "text"]:
        encoder = ClipEncoder(registry, kind)
        try:
            entry = corpus["visual_elements"][0]
            inputs = [local_asset(corpus["root"], entry["visual_asset_path"])] if kind == "image" else [
                "Schéma de l'architecture encodeur-décodeur du Transformer."]
            vector = encoder.encode(inputs)[0]
            assert vector.shape == (512,)
            assert np.isfinite(vector).all()
            assert abs(np.linalg.norm(vector)-1) < 1e-5
            vectors.append(vector)
        finally:
            encoder.close()
    assert np.isfinite(float(vectors[0] @ vectors[1]))


def test_real_qwen_description_provenance_and_cache(actual):
    registry, corpus = actual
    describer = QwenDescriber(registry)
    try:
        entry = corpus["visual_elements"][0]
        description, cached = describer.describe(
            local_asset(corpus["root"], entry["visual_asset_path"]),
            PROJECT_ROOT / "data/cache/descriptions")
        assert cached and describer.generated == 0
        assert description["generation_evidence"]["eval_count"] > 0
        assert description["generation_evidence"]["model"] == registry["qwen"]["identifier"]
        assert description["output"]["description_fr"]
        assert description["model_key"] == describer.model_key
    finally:
        describer.close()
