"""Préparer un corpus P2 sans le modifier et conserver ses relations sources."""
from pathlib import Path
import json

from maintidoc.ingestion import verify_assets
from maintidoc.ingestion.reference_validation import load_jsonl
from .vectors import content_hash


def local_asset(root, relative):
    if not relative or Path(relative).is_absolute():
        raise ValueError("Chemin relatif d'asset requis.")
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()) or not result.is_file():
        raise ValueError("Asset absent ou hors du document.")
    return result


def load_corpus(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not verify_assets(root, manifest)["passed"]:
        raise ValueError("Intégrité du corpus P2 invalide.")
    chunks = load_jsonl(root / "chunks.jsonl")
    entries = []
    for chunk in chunks:
        entries.append({"metadata": chunk["metadata"], "source_text": chunk["text"],
                        "extracted_evidence": {"start_char_idx": chunk["start_char_idx"],
                                               "end_char_idx": chunk["end_char_idx"]}})
    for element in manifest["elements"]:
        meta = dict(element["metadata"])
        evidence = {key: element[key] for key in [
            "label", "grid", "limitations", "raw_text_path", "crop_path", "crop_bbox",
            "component_element_ids"] if key in element}
        text = None
        if meta["element_type"] == "table":
            text = local_asset(root, element["raw_text_path"]).read_text(encoding="utf-8")
        entries.append({"metadata": meta, "source_text": text, "extracted_evidence": evidence})
    visual = []
    covered = {eid for e in manifest["elements"]
               if e["metadata"]["element_role"] == "logical_figure"
               for eid in e.get("component_element_ids", [])}
    skipped = []
    for entry in entries:
        meta = entry["metadata"]
        role = meta["element_role"]
        if role == "embedded_image" and meta["element_id"] in covered:
            skipped.append({"element_id": meta["element_id"],
                            "reason": "component_already_represented_by_logical_figure"})
            continue
        if role not in {"logical_figure", "embedded_image", "table"}:
            continue
        relative = entry["extracted_evidence"].get("crop_path") or meta["asset_path"]
        path = local_asset(root, relative)
        visual.append({**entry, "visual_asset_path": relative,
                       "visual_asset_sha256": content_hash(path.read_bytes())})
    return {"root": root, "manifest": manifest, "elements": entries,
            "visual_elements": visual, "skipped_redundant_images": skipped}


def text_representations(corpus, descriptions):
    records = []
    for entry in corpus["elements"]:
        meta = entry["metadata"]
        role = meta["element_role"]
        if role == "text_chunk":
            records.append({"element_id": meta["element_id"], "representation": "extracted_text",
                            "text": entry["source_text"], "provenance": {"kind": "extracted",
                            "source_role": role, "extraction_status": meta["extraction_status"]}})
        elif role == "table":
            grid = entry["extracted_evidence"].get("grid")
            # Champs explicitement étiquetés ; null reste null, statut partial conservé.
            payload = {"caption_original": meta["caption"],
                       "extraction_status": meta["extraction_status"],
                       "raw_extracted_text": entry["source_text"],
                       "available_structured_data": grid}
            # Exclure la géométrie numérique de l'embedding textuel sans perdre la preuve stockée.
            if grid:
                payload["available_structured_data"] = {
                    key: grid[key] for key in ["column_headers", "rows", "merged_cells", "row_roles"]
                    if key in grid
                }
                payload["available_structured_data"]["merged_cells"] = [
                    {k: cell[k] for k in ["row", "start_column", "end_column", "text"] if k in cell}
                    for cell in grid.get("merged_cells", [])]
            records.append({"element_id": meta["element_id"], "representation": "extracted_table",
                            "text": json.dumps(payload, ensure_ascii=False),
                            "provenance": {"kind": "extracted", "source_role": role,
                                           "extraction_status": meta["extraction_status"]}})
    for entry in corpus["visual_elements"]:
        eid = entry["metadata"]["element_id"]
        description = descriptions[eid]
        records.append({
            "element_id": eid, "representation": "generated_description",
            "text": json.dumps({"caption_original": entry["metadata"]["caption"],
                                "generated_description": description["output"]}, ensure_ascii=False),
            "provenance": {"kind": "generated", "description_cache_key": description["cache_key"],
                           "model_key": description["model_key"], "prompt_sha256": description["prompt_sha256"],
                           "source_role": entry["metadata"]["element_role"],
                           "extraction_status": entry["metadata"]["extraction_status"]},
        })
    return records
