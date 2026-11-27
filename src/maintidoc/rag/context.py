"""Contexte borné et pièces visuelles, avec provenance primaire/secondaire explicite."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import base64
import io
import json
import re
import unicodedata

from PIL import Image

from .repository import EvidenceRepository


def folded(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold())
                   if unicodedata.category(c) != "Mn")


def needs_vision(question, image_path=None):
    return image_path is not None or bool(re.search(
        r"figure|schema|image|visuel|illustr|tableau|complexite|mecanisme", folded(question)))


def excerpt(text, limit):
    text = text or ""
    if len(text) <= limit:
        return text
    half = max(0, (limit-35)//2)
    return text[:half] + "\n[extrait intermédiaire tronqué]\n" + text[-half:]


def table_view(evidence, question):
    grid = evidence.get("extracted_evidence", {}).get("grid")
    if not grid:
        return None
    words = set(re.findall(r"\w+", folded(question))) - {
        "de", "du", "des", "le", "la", "les", "un", "une", "est", "et", "dans", "quel", "quelle"}
    rows = grid["rows"]
    scores = [len(words & set(re.findall(r"\w+", folded(" ".join(c or "" for c in row)))))
              for row in rows]
    indices = sorted(range(len(rows)), key=lambda i: (-scores[i], i))[:2]
    if rows and len(rows)-1 not in indices:
        indices.append(len(rows)-1)
    indices = sorted(indices)
    headers = grid["column_headers"]
    return {
        "total_physical_rows": len(rows), "displayed_row_indices": indices,
        "rows_omitted": len(rows)-len(indices),
        "rows": [{"source_row_index": i,
                  "row_role": grid.get("row_roles", ["unspecified"]*len(rows))[i],
                  "cells": {(header or f"column_{col+1}"): value
                            for col, (header, value) in enumerate(zip(headers, rows[i]))}}
                 for i in indices],
        "spanning_cells": [
            {key: cell[key] for key in ["row", "start_column", "end_column", "text"] if key in cell}
            for cell in grid.get("merged_cells", []) if cell["row"] in indices],
        "note": "Blancs et cellules partielles conservés ; aucune imputation.",
    }


def source_asset_path(evidence):
    relative = evidence.get("visual_asset_path") or evidence.get("asset_path")
    if not relative:
        return None
    profile = evidence["document_metadata"]["profile_id"]
    return (Path("data/processed") / evidence["fingerprint"][:16] / profile / relative).as_posix()


@dataclass
class ContextPack:
    question: str
    mode: str
    records: list
    bindings: dict
    images: list
    image_info: list
    warnings: list
    context_chars: int

    def payload(self):
        return {
            "question": self.question, "retrieval_mode": self.mode,
            "evidence": self.records, "image_order": self.image_info,
            "warnings": self.warnings,
        }

    def public_view(self):
        return {**self.payload(), "context_chars": self.context_chars,
                "selected_evidence_ids": list(self.bindings),
                "image_count": len(self.images), "budget_type": "characters, not exact Qwen tokens"}


def prepare_image(path, max_side):
    path = Path(path)
    digest = sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as source:
        original = source.size
        image = source.convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        size = image.size
        output = io.BytesIO()
        image.save(output, format="PNG")
        image.close()
    data = output.getvalue()
    return base64.b64encode(data).decode("ascii"), {
        "original_sha256": digest, "prepared_sha256": sha256(data).hexdigest(),
        "original_size": list(original), "prepared_size": list(size),
    }


def build_context(question, selected, evidence, options, *, mode="multimodal",
                  image_path=None, asset_loader=EvidenceRepository.asset):
    records, warnings = [], []
    # Réserver de la place aux tokens visuels, à la sortie et à une réparation.
    visual_needed = mode == "multimodal" and needs_vision(question, image_path)
    budget = min(options.max_context_chars, 4200) if visual_needed and options.max_images else options.max_context_chars
    for selection in selected:
        item = evidence[selection["evidence_id"]]
        record = {
            "evidence_id": item["evidence_id"], "source_document": item["source_filename"],
            "page": item["page_number"], "element_type": item["element_type"],
            "document_kind": item.get("metadata", {}).get("document_kind", "unspecified"),
            "synthetic_fixture": item.get("synthetic_fixture", False),
            "element_role": item["element_role"], "extraction_status": item["extraction_status"],
            "caption_original": excerpt(item.get("caption"), 450),
            "extracted_text": excerpt(item.get("source_text"), 2000 if item["element_type"] == "text" else 650),
            "available_structured_rows": table_view(item, question),
            "generated_secondary_descriptions": [
                {"description_fr": excerpt(d["output"]["description_fr"], 300),
                 "uncertainties": d["output"].get("uncertainties", []),
                 "provenance": "generated_secondary_unverified"}
                for d in item.get("generated_descriptions", [])[:1]],
        }
        if item["extraction_status"] == "partial":
            record["source_uncertainty"] = "Extraction partielle ; cellules absentes non reconstituées."
        records.append(record)
    def encoded():
        return json.dumps(records, ensure_ascii=False, separators=(",", ":"))
    if len(encoded()) > budget:
        for record in records:
            record["generated_secondary_descriptions"] = []
        warnings.append("Descriptions secondaires omises pour respecter le budget.")
    for limit in [1500, 1100, 800, 500, 250]:
        if len(encoded()) <= budget:
            break
        for record in records:
            record["extracted_text"] = excerpt(record["extracted_text"], limit)
    while records and len(encoded()) > budget:
        records.pop()
        warnings.append("Une preuve de fin de classement a été omise pour respecter le budget.")
    bindings = {row["evidence_id"]: evidence[row["evidence_id"]] for row in records}
    images, image_info, seen_hashes = [], [], set()
    source_images = []
    if visual_needed and options.max_images:
        for row in records:
            item = bindings[row["evidence_id"]]
            if item.get("visual_asset_path"):
                try:
                    path = asset_loader(item)
                    if path is not None:
                        source_images.append((row["evidence_id"], path))
                except (ValueError, OSError):
                    warnings.append("Asset original indisponible ou empreinte invalide pour " + row["evidence_id"])
        candidates = []
        if image_path is not None:
            input_hash = sha256(Path(image_path).read_bytes()).hexdigest()
            linked = next((eid for eid, path in source_images
                           if sha256(path.read_bytes()).hexdigest() == input_hash), None)
            candidates.append((linked, Path(image_path), "user_image_matching_source" if linked else "user_image_unverified"))
        candidates.extend((eid, path, "original_source_crop") for eid, path in source_images)
        for eid, path, role in candidates:
            if len(images) >= options.max_images:
                break
            try:
                data, info = prepare_image(path, options.max_image_side)
            except (ValueError, OSError, Image.DecompressionBombError):
                warnings.append("Une image n'a pas pu être préparée.")
                continue
            if info["original_sha256"] in seen_hashes:
                continue
            seen_hashes.add(info["original_sha256"])
            images.append(data)
            image_info.append({"image_index": len(images), "evidence_id": eid, "role": role, **info})
    if visual_needed and not images:
        warnings.append("Interprétation visuelle demandée mais aucune image originale n'est fournie au modèle.")
    supplied = {info["evidence_id"] for info in image_info if info["evidence_id"]}
    for row in records:
        row["original_image_supplied"] = row["evidence_id"] in supplied
    # Inclure le champ ajouté dans le budget final, sans perdre les identifiants de liaison.
    while records and len(encoded()) > budget:
        removed = records.pop()
        bindings.pop(removed["evidence_id"])
        warnings.append("Preuve omise après ajout des indicateurs visuels.")
    image_bindings = set(bindings)
    for info in image_info:
        if info["evidence_id"] not in image_bindings:
            info["evidence_id"] = None
    return ContextPack(question, mode, records, bindings, images, image_info, warnings, len(encoded()))
