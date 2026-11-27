"""Repérage géométrique générique ; aucune valeur propre à un article."""
import re
import statistics

import pymupdf as fitz


def captions(page):
    found = []
    for block in page.get_text("blocks", sort=True):
        if block[6] != 0:
            continue
        match = re.match(r"^\s*(Figure|Fig\.|Table)\s+(\d+)\s*[:.]", block[4], re.I)
        if match:
            found.append({
                "kind": "table" if match[1].lower() == "table" else "figure",
                "number": int(match[2]), "text": block[4].strip(),
                "bbox": list(block[:4]),
            })
    return found


def horizontal_rules(page):
    rules = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l":
                a, b = item[1:3]
                if abs(a.y - b.y) < 0.8 and abs(a.x - b.x) > 30:
                    rules.append((min(a.x, b.x), (a.y + b.y) / 2, max(a.x, b.x)))
            elif item[0] == "re":
                rect = item[1]
                if rect.width > 30:
                    rules.extend([(rect.x0, rect.y0, rect.x1), (rect.x0, rect.y1, rect.x1)])
    return sorted(set(rules), key=lambda r: (r[1], r[0]))


def table_region(page, caption):
    """Suivre les traits horizontaux sous la légende, en arrêtant aux grands blancs."""
    cap = fitz.Rect(caption["bbox"])
    rules = [r for r in horizontal_rules(page)
             if r[1] >= cap.y1 - 1 and r[2] - r[0] >= page.rect.width * 0.4]
    if not rules or rules[0][1] - cap.y1 > 80:
        # Repli sur le bloc suivant uniquement : candidat explicitement incertain.
        below = [b for b in page.get_text("blocks", sort=True)
                 if b[6] == 0 and b[1] >= cap.y1]
        if not below:
            return cap, None, "caption_only"
        return fitz.Rect(below[0][:4]), None, "next_text_block"
    group = [rules[0]]
    for rule in rules[1:]:
        if rule[1] - group[-1][1] > 100:
            break
        if min(rule[2], group[0][2]) - max(rule[0], group[0][0]) > (group[0][2] - group[0][0]) * 0.7:
            group.append(rule)
    if len(group) < 2:
        return cap | fitz.Rect(group[0][0], group[0][1], group[0][2], group[0][1] + 10), None, "insufficient_rules"
    region = fitz.Rect(min(r[0] for r in group), group[0][1],
                       max(r[2] for r in group), group[-1][1])
    # Premier trait large après le bord supérieur : fin de l'en-tête.
    header_end = next((r[1] for r in group if r[1] > region.y0 + 4), None)
    return region, header_end, "caption_and_horizontal_rules"


def word_rows(words, tolerance=3.5):
    rows = []
    for word in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        center = (word[1] + word[3]) / 2
        if not rows or abs(center - statistics.median(
                (w[1] + w[3]) / 2 for w in rows[-1])) > tolerance:
            rows.append([word])
        else:
            rows[-1].append(word)
    return [sorted(row, key=lambda w: w[0]) for row in rows]


def runs(row, gap=5):
    groups = []
    for word in row:
        if not groups or word[0] - groups[-1][-1][2] > gap:
            groups.append([word])
        else:
            groups[-1].append(word)
    return groups


def geometry_grid(page, bbox, header_end):
    """Inférer les colonnes depuis l'en-tête ; conserver les fusions et blancs."""
    region = fitz.Rect(bbox)
    words = page.get_text("words", clip=region + (-1, -1, 1, 1))
    if header_end is None:
        return None
    header_words = [w for w in words if (w[1] + w[3]) / 2 < header_end]
    body_words = [w for w in words if (w[1] + w[3]) / 2 >= header_end]
    if not header_words or not body_words:
        return None
    grouped = [[(min(w[0] for w in g), max(w[2] for w in g))
                for g in runs(row)] for row in word_rows(header_words)]
    leaves = []
    for row in grouped:
        for start, end in row:
            # Supprimer les titres qui couvrent plusieurs sous-colonnes.
            if any(sum(min(end, b) > max(start, a) for a, b in other) >= 2
                   for other in grouped if other is not row):
                continue
            leaves.append([start, end])
    intervals = []
    for start, end in sorted(leaves):
        if intervals and start < intervals[-1][1]:
            intervals[-1][1] = max(end, intervals[-1][1])
        else:
            intervals.append([start, end])
    if len(intervals) < 2:
        return None
    first_body = min(w[0] for w in body_words)
    if intervals[0][0] - first_body > 8:
        label_words = [w for w in body_words if w[2] < intervals[0][0]]
        if label_words:
            intervals.insert(0, [min(w[0] for w in label_words), max(w[2] for w in label_words)])
    bounds = [region.x0]
    for left, right in zip(intervals, intervals[1:]):
        gap = right[0] - left[1]
        boundary = right[0] - 5 if gap > 25 else (left[1] + right[0]) / 2
        bounds.append(boundary)
    bounds.append(region.x1)
    header_parts = [[] for _ in intervals]
    header_groups = []
    for physical_header in word_rows(header_words):
        for group in runs(physical_header):
            left, right = min(w[0] for w in group), max(w[2] for w in group)
            covered = [i for i, (a, b) in enumerate(zip(bounds, bounds[1:]))
                       if min(right, b) > max(left, a)]
            content = " ".join(w[4] for w in group)
            if len(covered) > 1:
                header_groups.append({"text": content, "start_column": covered[0],
                                      "end_column": covered[-1]})
            for i in covered:
                header_parts[i].append(content)
    headers = [" ".join(parts) for parts in header_parts]
    rows, merged, cell_boxes = [], [], []
    for row_number, physical_row in enumerate(word_rows(body_words)):
        cells = [[] for _ in headers]
        boxes = [None for _ in headers]
        for group in runs(physical_row, gap=3.5):
            rect = fitz.Rect(min(w[0] for w in group), min(w[1] for w in group),
                             max(w[2] for w in group), max(w[3] for w in group))
            indices = [i for i, (a, b) in enumerate(zip(bounds, bounds[1:]))
                       if min(rect.x1, b) > max(rect.x0, a)]
            if not indices:
                continue
            column = indices[0]
            content = " ".join(w[4] for w in group)
            cells[column].append(content)
            boxes[column] = list(rect if boxes[column] is None else fitz.Rect(boxes[column]) | rect)
            if len(indices) > 1:
                merged.append({
                    "row": row_number, "start_column": column, "end_column": indices[-1],
                    "text": content, "bbox": list(rect),
                    "interpretation": "spanning_or_ambiguous; no value propagation",
                })
        rows.append([" ".join(cell) if cell else None for cell in cells])
        cell_boxes.append(boxes)
    return {
        "column_headers": headers, "column_boundaries": bounds,
        "rows": rows, "cell_bboxes": cell_boxes, "merged_cells": merged,
        "header_groups": header_groups,
        "row_roles": ["group_label" if row[0] and not any(row[1:]) else "data" for row in rows],
        "header_bbox": [region.x0, region.y0, region.x1, header_end],
    }


def detect_tables(page):
    attempts = []
    candidates = {}
    for strategy in ("lines", "lines_strict", "text"):
        try:
            tables = list(page.find_tables(strategy=strategy).tables)
            candidates[strategy] = [
                {"bbox": list(t.bbox), "rows": t.extract(), "row_count": t.row_count,
                 "column_count": t.col_count} for t in tables
            ]
            attempts.append({
                "method": strategy + "_page",
                "candidates": [{"bbox": t["bbox"], "rows": t["row_count"],
                                "columns": t["column_count"]} for t in candidates[strategy]],
                "status": "ok",
            })
        except Exception as exc:
            candidates[strategy] = []
            attempts.append({"method": strategy + "_page", "status": "error",
                             "error_type": type(exc).__name__})
    results = []
    for cap in [c for c in captions(page) if c["kind"] == "table"]:
        region, header_end, region_method = table_region(page, cap)
        local_attempts = []
        for strategy in ("lines", "text"):
            try:
                found = page.find_tables(clip=region + (-1, -1, 1, 1),
                                         strategy=strategy, min_words_vertical=2)
                local_attempts.append({
                    "method": strategy + "_region", "status": "ok",
                    "candidates": [{"bbox": list(t.bbox), "rows": t.row_count,
                                    "columns": t.col_count} for t in found.tables],
                })
            except Exception as exc:
                local_attempts.append({"method": strategy + "_region", "status": "error",
                                       "error_type": type(exc).__name__})
        grid = geometry_grid(page, region, header_end)
        results.append({
            "caption": cap["text"], "label": "Table " + str(cap["number"]),
            "bbox": list(region), "grid": grid, "status": "partial",
            "method": region_method + "+header_geometry",
            "limitations": [
                "Colonnes inférées : revue sémantique nécessaire ; aucun blanc rempli.",
                "Indices/exposants non convertis en LaTeX ; texte et spans PDF conservés.",
            ],
            "attempts": attempts + local_attempts,
        })
    # Tableaux quadrillés sans légende : ne pas inventer une légende.
    for native in candidates.get("lines", []):
        rect = fitz.Rect(native["bbox"])
        if native["row_count"] < 2 or native["column_count"] < 2:
            continue
        if any((rect & fitz.Rect(t["bbox"])).get_area() > rect.get_area() * 0.5 for t in results):
            continue
        results.append({
            "caption": None, "label": None, "bbox": native["bbox"],
            "grid": {"column_headers": native["rows"][0], "rows": native["rows"][1:],
                     "merged_cells": [], "cell_bboxes": None},
            "status": "partial", "method": "pymupdf.lines_without_caption",
            "limitations": ["Table sans légende : structure proposée à vérifier."],
            "attempts": attempts,
        })
    return results, attempts
