"""P2 : intégration locale sur le PDF fourni, distincte des fixtures synthétiques."""
from pathlib import Path
import json

import pytest

from maintidoc.config import PROJECT_ROOT
from maintidoc.ingestion import IngestionOptions, ingest_pdf, verify_assets
from maintidoc.ingestion.reference_validation import load_jsonl, validate_references

pytestmark = [pytest.mark.p2, pytest.mark.integration, pytest.mark.real_document]


@pytest.fixture(scope="module")
def actual_document():
    path = PROJECT_ROOT / "data/raw/attention is all you need.pdf"
    if not path.is_file():
        pytest.skip("Le PDF fourni doit être placé dans data/raw ; aucun téléchargement.")
    options = IngestionOptions(access_groups=("academic-demo",), document_kind="scientific_article")
    root, first = ingest_pdf(path, PROJECT_ROOT / "data/processed", options)
    _, second = ingest_pdf(path, PROJECT_ROOT / "data/processed", options)
    return root, first, second


def test_reference_facts_and_locations(actual_document):
    root, manifest, _ = actual_document
    fixture = json.loads((Path(__file__).parent / "fixtures/attention_reference.json").read_text(encoding="utf-8"))
    result = validate_references(root, manifest, fixture)
    assert result["all_passed"], result


def test_all_pages_and_source_accuracy(actual_document):
    root, manifest, _ = actual_document
    pages = load_jsonl(root / "pages.jsonl")
    assert len(pages) == 11
    assert all(p["text"].strip() for p in pages)
    assert {p["metadata"]["page_number"] for p in pages} == set(range(1, 12))
    by_page = {p["metadata"]["page_number"]: p["text"] for p in pages}
    for chunk in load_jsonl(root / "chunks.jsonl"):
        assert by_page[chunk["metadata"]["page_number"]][
            chunk["start_char_idx"]:chunk["end_char_idx"]] == chunk["text"]
        assert chunk["metadata"]["authorized_access_groups"] == ["academic-demo"]
        assert chunk["metadata"]["document_kind"] == "scientific_article"
        assert chunk["metadata"]["equipment_family"] is None
    assert manifest["errors"] == []


def test_image_figure_counts_and_table_partiality(actual_document):
    _, manifest, _ = actual_document
    # Les quantités réellement mesurées ne sont pas des cibles du moteur d'extraction.
    images = [e for e in manifest["elements"] if e["metadata"]["element_role"] == "embedded_image"]
    figures = [e for e in manifest["elements"] if e["metadata"]["element_role"] == "logical_figure"]
    assert manifest["embedded_image_count"] == len(images)
    assert manifest["logical_figure_count"] == len(figures)
    assert len(figures) != len(images)
    tables = [e for e in manifest["elements"] if e["metadata"]["element_type"] == "table"]
    assert [t["metadata"]["page_number"] for t in tables] == [6, 8, 9]
    assert all(t["grid"] and t["metadata"]["extraction_status"] == "partial" for t in tables)
    assert tables[1]["grid"]["merged_cells"]
    assert tables[2]["grid"]["merged_cells"]


def test_real_document_repeatability_and_integrity(actual_document):
    root, first, second = actual_document
    assert first["element_ids"] == second["element_ids"]
    assert first["assets"] == second["assets"]
    assert verify_assets(root, second)["passed"]
    text = (root / "manifest.json").read_text(encoding="utf-8")
    assert str(PROJECT_ROOT) not in text
    assert all(not Path(asset["path"]).is_absolute() for asset in second["assets"])
