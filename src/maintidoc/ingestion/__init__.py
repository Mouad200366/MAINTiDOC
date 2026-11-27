"""Extraction PDF locale et reproductible, sans modèle ni accès PostgreSQL."""
from .models import IngestionOptions
from .pipeline import ingest_pdf, verify_assets
from .reader import LocalPDFReader

__all__ = ["IngestionOptions", "LocalPDFReader", "ingest_pdf", "verify_assets"]
