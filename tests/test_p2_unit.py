"""P2 : fixtures PDF synthétiques, sans base ni réseau."""
import json
from pathlib import Path
import socket

import pymupdf as fitz
import pytest
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document, TextNode

from maintidoc.ingestion import IngestionOptions, LocalPDFReader, ingest_pdf, verify_assets
from maintidoc.ingestion.models import lexical_tokens
from maintidoc.ingestion.pipeline import AssetWriter
from maintidoc.ingestion.reader import validate_pdf
from maintidoc.ingestion.reference_validation import load_jsonl

pytestmark = pytest.mark.p2


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("P2 ne doit pas accéder au réseau.")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    import nltk
    import tiktoken
    monkeypatch.setattr(nltk, "download", forbidden)
    monkeypatch.setattr(tiktoken, "get_encoding", forbidden)


@pytest.fixture
def synthetic_pdf(tmp_path):
    path = tmp_path / "synthetic.pdf"
    with fitz.open() as pdf:
        first = pdf.new_page()
        text = "A local source sentence with mathematical value N = 6. " * 20
        remaining = first.insert_textbox(fitz.Rect(50, 35, 545, 225), text, fontsize=10)
        assert remaining >= 0
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 100, 50), False)
        pix.clear_with(180)
        first.insert_image(fitz.Rect(70, 260, 270, 360), stream=pix.tobytes("png"))
        first.insert_text((70, 385), "Figure 1: Synthetic raster figure.", fontsize=10)
        second = pdf.new_page()
        second.insert_text((60, 25), "Second page source accuracy.", fontsize=10)
        second.insert_text((60, 60), "Table 1: Synthetic infrastructure values.", fontsize=10)
        for y in [80, 110, 140, 170]:
            second.draw_line((60, y), (350, y))
        for x in [60, 210, 350]:
            second.draw_line((x, 80), (x, 170))
        for y, left, right in [(100, "Name", "Value"), (130, "alpha", "1"), (160, "beta", "2")]:
            second.insert_text((75, y), left, fontsize=10)
            second.insert_text((230, y), right, fontsize=10)
        second.draw_rect(fitz.Rect(80, 300, 160, 350))
        second.draw_rect(fitz.Rect(200, 300, 280, 350))
        second.draw_line((160, 325), (200, 325))
        second.insert_text((70, 380), "Figure 2: Synthetic vector diagram.", fontsize=10)
        pdf.save(path)
    return path


@pytest.fixture
def options():
    return IngestionOptions(access_groups=("synthetic-demo",), chunk_size=64, chunk_overlap=8)


@pytest.fixture
def extracted(synthetic_pdf, tmp_path, options):
    return ingest_pdf(synthetic_pdf, tmp_path / "processed", options)


def test_missing_pdf(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_pdf(tmp_path / "missing.pdf")


@pytest.mark.parametrize("filename,contents", [("bad.pdf", b"not a PDF"), ("bad.txt", b"hello")])
def test_invalid_pdf(tmp_path, filename, contents):
    path = tmp_path / filename
    path.write_bytes(contents)
    with pytest.raises(ValueError):
        validate_pdf(path)


def test_encrypted_pdf_rejected(tmp_path):
    path = tmp_path / "encrypted.pdf"
    with fitz.open() as pdf:
        pdf.new_page()
        pdf.save(path, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="synthetic-owner",
                 user_pw="synthetic-user")
    with pytest.raises(ValueError, match="chiffré"):
        validate_pdf(path)


@pytest.mark.parametrize("size,overlap,groups", [(0, 0, ("demo",)), (64, 64, ("demo",)),
                                               (64, -1, ("demo",)), (64, 8, ())])
def test_invalid_options(size, overlap, groups):
    with pytest.raises(ValueError):
        IngestionOptions(access_groups=groups, chunk_size=size, chunk_overlap=overlap)


def test_reader_interface_and_page_text(synthetic_pdf, options):
    reader = LocalPDFReader()
    assert isinstance(reader, BaseReader)
    pages = reader.load_data(synthetic_pdf, options=options)
    assert len(pages) == 2
    assert all(isinstance(page, Document) and page.text.strip() for page in pages)
    assert "N = 6" in pages[0].text
    assert pages[1].metadata["page_number"] == 2


def test_chunks_metadata_offsets_and_budget(extracted):
    root, manifest = extracted
    pages = {p["metadata"]["page_number"]: p for p in load_jsonl(root / "pages.jsonl")}
    chunks = load_jsonl(root / "chunks.jsonl")
    assert len(chunks) > 2
    required = {"document_id", "sha256", "source_filename", "page_number", "element_id",
                "element_type", "bbox", "extraction_method", "extraction_status",
                "equipment_family", "authorized_access_groups", "document_kind"}
    for record in chunks:
        node = TextNode.from_dict({k: v for k, v in record.items() if k != "token_count"})
        assert required <= node.metadata.keys()
        assert node.metadata["element_id"] == node.node_id
        assert node.metadata["authorized_access_groups"] == ["synthetic-demo"]
        source = pages[node.metadata["page_number"]]["text"]
        assert source[node.start_char_idx:node.end_char_idx] == node.text
        assert record["token_count"] == len(lexical_tokens(node.text)) <= 64
    assert manifest["tokenizer"]["downloads"] is False


def test_embedded_image_and_raster_and_vector_figures(extracted):
    root, manifest = extracted
    assert manifest["embedded_image_count"] == 1
    assert manifest["logical_figure_count"] == 2
    figures = [e for e in manifest["elements"] if e["metadata"]["element_role"] == "logical_figure"]
    assert [e["metadata"]["page_number"] for e in figures] == [1, 2]
    assert figures[0]["component_element_ids"]
    assert figures[1]["component_element_ids"] == []
    for figure in figures:
        pix = fitz.Pixmap(str(root / figure["metadata"]["asset_path"]))
        assert pix.width > 0 and pix.height > 0


def test_structured_table_and_assets(extracted, synthetic_pdf):
    root, manifest = extracted
    tables = [e for e in manifest["elements"] if e["metadata"]["element_type"] == "table"]
    assert len(tables) == 1
    table = tables[0]
    assert table["grid"]["column_headers"] == ["Name", "Value"]
    assert table["grid"]["rows"] == [["alpha", "1"], ["beta", "2"]]
    assert table["metadata"]["extraction_status"] == "partial"
    assert {"lines_page", "text_page", "text_region"} <= {
        a["method"] for a in table["detection_attempts"]}
    for key in ["csv_path", "markdown_path", "crop_path", "raw_text_path"]:
        assert (root / table[key]).is_file()
    assert verify_assets(root, manifest)["passed"]
    with fitz.open(synthetic_pdf) as pdf:
        expected = pdf[1].get_pixmap(clip=fitz.Rect(table["crop_bbox"]), dpi=144, alpha=False)
        assert (root / table["crop_path"]).read_bytes() == expected.tobytes("png")


def test_repeated_ingestion_stable(synthetic_pdf, tmp_path, options):
    root, first = ingest_pdf(synthetic_pdf, tmp_path / "processed", options)
    previous_assets = list(first["assets"])
    again_root, second = ingest_pdf(synthetic_pdf, tmp_path / "processed", options)
    assert root == again_root
    assert first["element_ids"] == second["element_ids"]
    assert len(second["element_ids"]) == len(set(second["element_ids"]))
    assert previous_assets == second["assets"]
    assert verify_assets(root, second)["passed"]


def test_different_options_isolate_outputs(synthetic_pdf, tmp_path, options):
    root, _ = ingest_pdf(synthetic_pdf, tmp_path / "processed", options)
    second_root, _ = ingest_pdf(synthetic_pdf, tmp_path / "processed", IngestionOptions(
        access_groups=("different-demo",), chunk_size=64, chunk_overlap=8))
    assert root != second_root


def test_integrity_detects_tampering(extracted):
    root, manifest = extracted
    (root / "chunks.jsonl").write_text("altered", encoding="utf-8")
    result = verify_assets(root, manifest)
    assert not result["passed"]
    assert "chunks.jsonl" in result["failures"]


def test_writer_rejects_traversal(tmp_path):
    with pytest.raises(ValueError):
        AssetWriter(tmp_path / "out").write("../escape.txt", "bad")


def test_empty_digital_page_recorded_without_ocr(tmp_path, options):
    path = tmp_path / "empty.pdf"
    with fitz.open() as pdf:
        pdf.new_page()
        pdf.save(path)
    root, manifest = ingest_pdf(path, tmp_path / "processed", options)
    assert manifest["text_chunk_count"] == 0
    assert manifest["errors"][0]["error_type"] == "empty_text_no_ocr"
    assert manifest["pages"][0]["extraction_status"] == "empty"
