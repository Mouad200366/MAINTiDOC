"""Fusion par rangs uniquement ; les scores BGE/CLIP ne sont jamais additionnés."""
def canonical_id(element_id, aliases):
    seen = set()
    while element_id in aliases and element_id not in seen:
        seen.add(element_id)
        element_id = aliases[element_id]
    return element_id


def reciprocal_rank_fusion(rankings, k=60, aliases=None):
    if k <= 0:
        raise ValueError("k doit être strictement positif.")
    aliases = aliases or {}
    fused = {}
    for channel, ranking in rankings.items():
        seen = set()
        for position, item in enumerate(ranking, 1):
            eid = canonical_id(item["element_id"], aliases)
            if eid in seen:
                continue
            seen.add(eid)
            rank = int(item.get("rank", position))
            if rank < 1:
                raise ValueError("Rang non positif.")
            result = fused.setdefault(eid, {"evidence_id": eid, "rrf_score": 0.0, "contributors": []})
            result["rrf_score"] += 1.0 / (k + rank)
            result["contributors"].append({
                "channel": channel, "rank": rank, "original_element_id": item["element_id"],
                "similarity": item.get("score"), "space_id": item.get("space_id"),
                "modality": item.get("modality"), "representation": item.get("representation"),
            })
    ordered = sorted(fused.values(), key=lambda row: (-row["rrf_score"], row["evidence_id"]))
    return [{**row, "fused_rank": rank} for rank, row in enumerate(ordered, 1)]


def select_evidence(fused, evidence, rankings, limit=5, visual_needed=False, preferred_ids=None):
    """Réserver une preuve textuelle et, si utile, visuelle, puis diversifier le RRF."""
    selected, counts = [], {"text": 0, "table": 0, "image": 0}
    by_id = {row["evidence_id"]: row for row in fused}
    def add(eid, reason):
        if eid not in evidence or eid not in by_id or eid in {s["evidence_id"] for s in selected}:
            return
        kind = evidence[eid]["element_type"]
        if len(selected) >= limit or counts[kind] >= 2:
            return
        selected.append({**by_id[eid], "selection_reason": reason})
        counts[kind] += 1
    for eid in preferred_ids or []:
        add(eid, "explicit_source_reference")
    for row in rankings.get("text", []):
        eid = row["element_id"]
        if eid in evidence and evidence[eid]["element_type"] == "text":
            add(eid, "textual_source_anchor")
            break
    if visual_needed:
        for channel in ["image", "visual"]:
            for row in rankings.get(channel, []):
                if row["element_id"] in evidence:
                    add(row["element_id"], "visual_source_anchor")
                    break
            if counts["image"] or counts["table"]:
                break
    for row in fused:
        add(row["evidence_id"], "rrf_with_type_diversity")
    return selected
