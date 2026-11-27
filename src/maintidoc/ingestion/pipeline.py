"""Pipeline PDF multimodal local, sans index ni embedding."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import csv
import io
import json
import time

import pymupdf as fitz
from llama_index.core.node_parser import SentenceSplitter

from .layout import captions, detect_tables
from .models import PIPELINE_VERSION, TOKEN_PATTERN, IngestionOptions, lexical_tokens, metadata, sentences, stable_id
from .reader import LocalPDFReader, validate_pdf


class AssetWriter:
    def __init__(self, root):
        self.root = root
        self.assets = {}

    def write(self, relative, data):
        path = self.root / relative
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Chemin de sortie hors du document.")
        path.parent.mkdir(parents=True, exist_ok=True)
        content = data.encode("utf-8") if isinstance(data, str) else data
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)
        self.assets[relative] = {"path": relative, "bytes": len(content),
                                 "sha256": sha256(content).hexdigest()}
        return relative

    def json(self, relative, data):
        return self.write(relative, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def render_crop(page, bbox, writer, relative, dpi):
    rect = fitz.Rect(bbox) & page.rect
    if rect.is_empty:
        raise ValueError("Zone de recadrage vide.")
    pixmap = page.get_pixmap(clip=rect, dpi=dpi, alpha=False)
    return writer.write(relative, pixmap.tobytes("png"))


def spans(page, bbox=None):
    result = []
    for block in page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT, clip=bbox)["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                result.append({key: span[key] for key in
                               ("text", "bbox", "origin", "font", "size", "flags")})
    return result


def extract_images(pdf, page, fingerprint, filename, options, writer):
    result, errors = [], []
    for index, info in enumerate(page.get_image_info(xrefs=True)):
        bbox = info["bbox"]
        meta = metadata(fingerprint, filename, page.number + 1, "image", "embedded_image",
                        [index, list(bbox)], options, bbox=bbox,
                        method="pymupdf.get_image_info+extract_image")
        eid = meta["element_id"]
        try:
            xref = info.get("xref", 0)
            if xref:
                native = pdf.extract_image(xref)
                meta["asset_path"] = writer.write(f"images/{eid}.{native['ext']}", native["image"])
                if native.get("smask"):
                    mask = pdf.extract_image(native["smask"])
                    meta["mask_asset_path"] = writer.write(f"images/{eid}-mask.{mask['ext']}", mask["image"])
            else:
                # Images inline : les blocs conservent le flux natif décodé par PyMuPDF.
                blocks = page.get_text("dict")["blocks"]
                block = next(b for b in blocks if b["type"] == 1 and fitz.Rect(b["bbox"]) == fitz.Rect(bbox))
                meta["asset_path"] = writer.write(f"images/{eid}.{block['ext']}", block["image"])
            crop = render_crop(page, bbox, writer, f"images/{eid}-page.png", options.crop_dpi)
            result.append({"metadata": meta, "xref": xref, "crop_path": crop,
                           "width": info["width"], "height": info["height"]})
        except Exception as exc:
            meta["extraction_status"] = "partial"
            result.append({"metadata": meta, "error_type": type(exc).__name__})
            errors.append({"page_number": page.number + 1, "element_id": eid,
                           "operation": "embedded_image", "error_type": type(exc).__name__})
    return result, errors


def extract_figures(page, image_elements, fingerprint, filename, options, writer):
    results = []
    figure_captions = [cap for cap in captions(page) if cap["kind"] == "figure"]
    previous_caption_bottom = 0
    for cap in figure_captions:
        cap_rect = fitz.Rect(cap["bbox"])
        components = [e for e in image_elements if
                      fitz.Rect(e["metadata"]["bbox"]).y1 <= cap_rect.y0 + 5
                      and fitz.Rect(e["metadata"]["bbox"]).y0 >= previous_caption_bottom]
        rectangles = [fitz.Rect(e["metadata"]["bbox"]) for e in components]
        for drawing in page.get_drawings():
            rect = drawing["rect"]
            if rect.y1 <= cap_rect.y0 + 5 and rect.y0 >= previous_caption_bottom and rect.get_area() > 10:
                rectangles.append(rect)
        rect = fitz.Rect(cap_rect)
        if rectangles:
            for item in rectangles:
                rect |= item
            # Titres ou repères textuels proches de la zone visuelle.
            for block in page.get_text("blocks"):
                b = fitz.Rect(block[:4])
                if block[6] == 0 and b.y0 >= rect.y0 - 24 and b.y1 <= cap_rect.y0 and b.intersects(
                        fitz.Rect(rect.x0 - 25, rect.y0 - 24, rect.x1 + 25, cap_rect.y0)):
                    rect |= b
        meta = metadata(
            fingerprint, filename, page.number + 1, "image", "logical_figure",
            [cap["number"], cap["bbox"]], options, bbox=rect, caption=cap["text"],
            method="caption+embedded_images+vector_geometry",
            status="complete" if rectangles else "partial",
        )
        eid = meta["element_id"]
        meta["asset_path"] = render_crop(page, rect + (-3, -3, 3, 3), writer,
                                        f"images/{eid}-figure.png", options.crop_dpi)
        results.append({"metadata": meta, "label": "Figure " + str(cap["number"]),
                        "component_element_ids": [e["metadata"]["element_id"] for e in components],
                        "crop_bbox": list((rect + (-3, -3, 3, 3)) & page.rect)})
        previous_caption_bottom = cap_rect.y1
    return results


def export_table(page, detected, fingerprint, filename, options, writer, index):
    meta = metadata(
        fingerprint, filename, page.number + 1, "table", "table",
        [detected["label"], detected["bbox"], index], options,
        bbox=detected["bbox"], caption=detected["caption"],
        method=detected["method"], status=detected["status"],
    )
    eid = meta["element_id"]
    rect = fitz.Rect(detected["bbox"])
    cap = next((c for c in captions(page) if c["text"] == detected["caption"]), None)
    crop_rect = rect | fitz.Rect(cap["bbox"]) if cap else rect
    crop = render_crop(page, crop_rect + (-3, -3, 3, 3), writer,
                       f"tables/{eid}.png", options.crop_dpi)
    raw_text = page.get_text("text", clip=rect + (-1, -1, 1, 1), sort=True)
    raw_path = writer.write(f"tables/{eid}.txt", raw_text)
    grid = detected["grid"]
    meta["asset_path"] = f"tables/{eid}.json"
    table = {
        "metadata": meta, "label": detected["label"], "grid": grid,
        "raw_text_path": raw_path, "crop_path": crop, "crop_bbox": list((crop_rect + (-3, -3, 3, 3)) & page.rect),
        "raw_spans": spans(page, rect + (-1, -1, 1, 1)),
        "detection_attempts": detected["attempts"],
        "limitations": detected["limitations"],
    }
    if grid:
        stream = io.StringIO(newline="")
        csv.writer(stream).writerows([grid["column_headers"], *grid["rows"]])
        table["csv_path"] = writer.write(f"tables/{eid}.csv", stream.getvalue())
        def cell(value):
            return (value or "").replace("|", "\\|").replace("\n", "<br>")
        headers = [cell(h) or f"col_{i+1}" for i, h in enumerate(grid["column_headers"])]
        md = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
        md.extend("| " + " | ".join(cell(c) for c in row) + " |" for row in grid["rows"])
        note = "\n\nExtraction partielle : blancs non imputés ; consulter les cellules fusionnées, le texte et les spans dans le JSON.\n"
        table["markdown_path"] = writer.write(f"tables/{eid}.md", "\n".join(md) + note)
    writer.json(meta["asset_path"], table)
    return table


def ingest_pdf(pdf_path, output_root, options: IngestionOptions):
    started = time.perf_counter()
    path = Path(pdf_path)
    fingerprint = validate_pdf(path)
    dependencies = {"llama-index-core": version("llama-index-core"), "PyMuPDF": version("PyMuPDF")}
    profile = stable_id(PIPELINE_VERSION, options.to_dict(), dependencies)[:16]
    root = Path(output_root) / fingerprint[:16] / profile
    if not root.resolve().is_relative_to(Path(output_root).resolve()):
        raise ValueError("Répertoire de sortie invalide.")
    writer = AssetWriter(root)
    documents = LocalPDFReader().load_data(path, options=options)
    elements, pages, chunks, errors, table_diagnostics = [], [], [], [], []
    splitter = SentenceSplitter(
        chunk_size=options.chunk_size, chunk_overlap=options.chunk_overlap,
        tokenizer=lexical_tokens, chunking_tokenizer_fn=sentences,
        include_metadata=False, include_prev_next_rel=True,
        id_func=lambda index, doc: stable_id(doc.id_, profile, "chunk", index),
    )
    with fitz.open(path) as pdf:
        for page, document in zip(pdf, documents):
            number = page.number + 1
            page_path = writer.write(f"text/page-{number:03d}.txt", document.text)
            span_path = writer.json(f"text/page-{number:03d}.spans.json", spans(page))
            document.metadata["asset_path"] = page_path
            document.metadata["spans_path"] = span_path
            page_record = {"metadata": document.metadata, "text": document.text,
                           "character_count": len(document.text)}
            pages.append(page_record)
            if not document.text.strip():
                errors.append({"page_number": number, "operation": "page_text",
                               "error_type": "empty_text_no_ocr"})
            # include_metadata=False n'empêche pas le budget metadata-aware de LlamaIndex.
            # Les métadonnées sont jointes aux nodes après découpage, hors budget de texte.
            document.excluded_embed_metadata_keys = list(document.metadata)
            document.excluded_llm_metadata_keys = list(document.metadata)
            nodes = (splitter.get_nodes_from_documents([document], show_progress=False)
                     if document.text.strip() else [])
            for index, node in enumerate(nodes):
                node.metadata = dict(document.metadata)
                node.metadata.update({
                    "element_id": node.node_id, "element_role": "text_chunk",
                    "extraction_method": "pymupdf+llama_index.SentenceSplitter",
                    "chunk_index": index, "bbox_precision": "page",
                })
                if document.text[node.start_char_idx:node.end_char_idx] != node.text:
                    raise RuntimeError("Un chunk ne correspond pas à sa page source.")
                record = node.to_dict()
                record["token_count"] = len(lexical_tokens(node.text))
                if record["token_count"] > options.chunk_size:
                    raise RuntimeError("Taille de chunk supérieure à la configuration.")
                chunks.append(record)
            images, image_errors = extract_images(pdf, page, fingerprint, path.name, options, writer)
            elements.extend(images)
            errors.extend(image_errors)
            figures = extract_figures(page, images, fingerprint, path.name, options, writer)
            elements.extend(figures)
            tables, attempts = detect_tables(page)
            table_diagnostics.append({"page_number": number, "attempts": attempts})
            failed_attempts = {(a["method"], a.get("error_type", "unknown"))
                               for a in attempts + [a for t in tables for a in t["attempts"]]
                               if a["status"] == "error"}
            errors.extend({"page_number": number, "operation": method, "error_type": error}
                          for method, error in sorted(failed_attempts))
            for index, table in enumerate(tables):
                # Éviter les faux tableaux issus des traits internes d'une figure.
                rect = fitz.Rect(table["bbox"])
                if table["caption"] is None and any(
                    (rect & fitz.Rect(fig["metadata"]["bbox"])).get_area() > rect.get_area() * 0.5
                    for fig in figures
                ):
                    continue
                elements.append(export_table(page, table, fingerprint, path.name, options, writer, index))
    writer.write("pages.jsonl", "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages))
    writer.write("chunks.jsonl", "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks))
    writer.json("table_detection.json", table_diagnostics)
    ids = [p["metadata"]["element_id"] for p in pages] + [c["id_"] for c in chunks] + [
        e["metadata"]["element_id"] for e in elements]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Identifiants d'éléments dupliqués.")
    roles = [e["metadata"]["element_role"] for e in elements]
    manifest = {
        "schema_version": 1, "pipeline_version": PIPELINE_VERSION,
        "document_id": "doc_" + fingerprint, "document_version": fingerprint,
        "source_filename": path.name, "sha256": fingerprint,
        "document_kind": options.document_kind,
        "equipment_family": options.equipment_family,
        "authorized_access_groups": sorted(set(options.access_groups)),
        "profile_id": profile, "options": options.to_dict(), "dependencies": dependencies,
        "tokenizer": {
            "name": "local_unicode_lexical_v1", "pattern": TOKEN_PATTERN,
            "token_definition": "Unicode word run or one non-whitespace punctuation character",
            "sentence_boundaries": "whitespace following . ! ?; no abbreviation model",
            "metadata_consumes_chunk_budget": False,
            "overlap_behavior": "SentenceSplitter packs whole segments; actual overlap may be below 64",
            "model_tokenizer": False, "downloads": False,
        },
        "page_count": len(pages), "text_character_count": sum(p["character_count"] for p in pages),
        "text_chunk_count": len(chunks),
        "embedded_image_count": roles.count("embedded_image"),
        "unique_embedded_asset_count": len({writer.assets[e["metadata"]["asset_path"]]["sha256"]
                                           for e in elements if e["metadata"]["element_role"] == "embedded_image"
                                           and e["metadata"]["asset_path"]}),
        "logical_figure_count": roles.count("logical_figure"), "table_count": roles.count("table"),
        "pages": [p["metadata"] for p in pages], "elements": elements, "element_ids": sorted(ids),
        "errors": errors,
        "limitations": [
            "Figures logiques repérées par légendes et géométrie, sans reconnaissance visuelle.",
            "Tableaux sans bordures/légendes et mises en page complexes non garantis.",
            "Tableaux géométriques conservés en statut partial, même lorsque les valeurs de référence sont présentes.",
            "Ordre de lecture et indices/exposants dépendants du PDF ; texte et spans d'origine conservés.",
            "Groupes d'accès = métadonnées de démonstration ; aucun contrôle d'autorisation applicatif en P2.",
        ],
        "execution_seconds": round(time.perf_counter() - started, 6),
        "assets": list(sorted(writer.assets.values(), key=lambda a: a["path"])),
    }
    writer.json("manifest.json", manifest)
    return root, manifest


def verify_assets(root, manifest):
    """Vérifier tous les fichiers déclarés, leur confinement, taille et empreinte."""
    root = Path(root).resolve()
    failures = []
    for asset in manifest["assets"]:
        path = (root / asset["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            failures.append(asset["path"])
            continue
        content = path.read_bytes()
        if len(content) != asset["bytes"] or sha256(content).hexdigest() != asset["sha256"]:
            failures.append(asset["path"])
    return {"checked_files": len(manifest["assets"]), "passed": not failures, "failures": failures}
