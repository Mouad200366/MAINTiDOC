"""Lecteur PyMuPDF conforme à BaseReader de LlamaIndex."""
from hashlib import file_digest
from pathlib import Path

import pymupdf
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document

from .models import IngestionOptions, metadata


def validate_pdf(path: Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("PDF d'entrée absent.")
    if path.suffix.lower() != ".pdf":
        raise ValueError("Un fichier PDF est requis.")
    try:
        with pymupdf.open(path) as pdf:
            if not pdf.is_pdf or pdf.needs_pass or pdf.page_count < 1:
                raise ValueError("PDF vide, chiffré ou format non pris en charge.")
    except pymupdf.FileDataError as exc:
        raise ValueError("PDF illisible.") from exc
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class LocalPDFReader(BaseReader):
    def lazy_load_data(self, file_path, options: IngestionOptions, **kwargs):
        path = Path(file_path)
        fingerprint = validate_pdf(path)
        with pymupdf.open(path) as pdf:
            for page in pdf:
                text = page.get_text("text", sort=True)
                meta = metadata(
                    fingerprint, path.name, page.number + 1, "text", "page_text", "page",
                    options, bbox=page.rect, method="pymupdf.get_text(sort=True)",
                    status="complete" if text.strip() else "empty",
                )
                yield Document(id_=meta["element_id"], text=text, metadata=meta)
