"""Options et identifiants déterministes du pipeline."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import re

PIPELINE_VERSION = "p2.3"
TOKEN_PATTERN = r"\w+|[^\w\s]"


@dataclass(frozen=True)
class IngestionOptions:
    access_groups: tuple[str, ...]
    chunk_size: int = 512
    chunk_overlap: int = 64
    document_kind: str = "unspecified"
    equipment_family: str | None = None
    crop_dpi: int = 144

    def __post_init__(self):
        if self.chunk_size <= 0 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Exiger chunk_size > chunk_overlap >= 0.")
        if not self.access_groups or any(not g.strip() for g in self.access_groups):
            raise ValueError("Configurer explicitement au moins un groupe d'accès.")
        if not 72 <= self.crop_dpi <= 300:
            raise ValueError("La résolution doit être comprise entre 72 et 300 dpi.")

    def to_dict(self):
        value = asdict(self)
        value["access_groups"] = sorted(set(self.access_groups))
        return value


def stable_id(*parts) -> str:
    encoded = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()[:32]


def lexical_tokens(text: str) -> list[str]:
    """Token local = suite Unicode de lettres/chiffres/underscore ou ponctuation isolée."""
    return re.findall(TOKEN_PATTERN, text, flags=re.UNICODE)


def sentences(text: str) -> list[str]:
    """Frontières simples sans NLTK/Punkt ; conserver les espaces dans les segments."""
    return re.split(r"(?<=[.!?])(?=\s)", text)


def metadata(fingerprint, filename, page_number, kind, role, locator, options,
             bbox=None, caption=None, asset_path=None, method="pymupdf", status="complete"):
    eid = stable_id(fingerprint, page_number, role, locator)
    return {
        "document_id": "doc_" + fingerprint,
        "document_version": fingerprint,
        "sha256": fingerprint,
        "source_filename": filename,
        "page_number": page_number,
        "element_id": eid,
        "element_type": kind,
        "element_role": role,
        "caption": caption,
        "bbox": [round(float(x), 4) for x in bbox] if bbox is not None else None,
        "asset_path": asset_path,
        "extraction_method": method,
        "extraction_status": status,
        "document_kind": options.document_kind,
        "equipment_family": options.equipment_family,
        "authorized_access_groups": sorted(set(options.access_groups)),
    }
