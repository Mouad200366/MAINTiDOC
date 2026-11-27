"""Validation déclarative séparée de l'extraction, sans correction des données."""
from pathlib import Path
import json
import re


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def validate_references(root, manifest, fixture):
    pages = load_jsonl(Path(root) / "pages.jsonl")
    results = []
    for reference in fixture["facts"]:
        evidence = None
        if reference["kind"] == "text_pattern":
            for page in pages:
                if page["metadata"]["page_number"] not in reference["pages"]:
                    continue
                match = re.search(reference["pattern"], page["text"])
                if match:
                    evidence = {
                        "value": match["value"], "page_number": page["metadata"]["page_number"],
                        "element_id": page["metadata"]["element_id"],
                        "source_excerpt": match[0],
                    }
                    break
        else:
            for element in manifest["elements"]:
                if element.get("label") != reference["table_label"] or not element.get("grid"):
                    continue
                grid = element["grid"]
                column = next((i for i, header in enumerate(grid["column_headers"])
                               if header and all(token in header for token in reference["column_contains"])), None)
                row = next((row for row in grid["rows"] if row[0] == reference["row_label"]), None)
                if row is not None and column is not None:
                    evidence = {
                        "value": row[column], "page_number": element["metadata"]["page_number"],
                        "element_id": element["metadata"]["element_id"],
                        "row_label": row[0], "column_index": column,
                        "column_header": grid["column_headers"][column],
                    }
                    break
        try:
            passed = evidence is not None and float(evidence["value"]) == float(reference["expected"])
        except (TypeError, ValueError):
            passed = False
        results.append({"name": reference["name"], "expected": reference["expected"],
                        "passed": passed, "evidence": evidence})
    locations = []
    for expected in fixture["locations"]:
        matching = [e for e in manifest["elements"] if e.get("label") == expected["label"]
                    and e["metadata"]["element_role"] == expected["role"]]
        observed = [e["metadata"]["page_number"] for e in matching]
        locations.append({**expected, "observed_pages": observed,
                          "passed": observed == [expected["page"]]})
    return {
        "fingerprint_matches": manifest["sha256"] == fixture["sha256"],
        "page_count_matches": manifest["page_count"] == fixture["page_count"],
        "facts": results, "locations": locations,
        "all_passed": (manifest["sha256"] == fixture["sha256"]
                       and manifest["page_count"] == fixture["page_count"]
                       and all(r["passed"] for r in results + locations)),
    }
