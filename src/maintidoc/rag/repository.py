"""Lectures de preuves autorisées ; aucune transaction n'est conservée pendant Qwen."""
from hashlib import sha256
from pathlib import Path

from maintidoc.config import PROJECT_ROOT
from maintidoc.indexing.embeddings import description_identity, visual_identity
from maintidoc.indexing.store import VectorStore
from maintidoc.indexing.vectors import content_hash


class EvidenceRepository:
    def __init__(self, registry, store=None):
        self.store = store or VectorStore()
        self.visual_key = content_hash(visual_identity(registry))
        self.description_key = content_hash(description_identity(registry))

    def visible_count(self, groups, document_id=None):
        if not groups:
            return 0
        with self.store.connection() as conn:
            return conn.execute(
                "SELECT count(*) AS n FROM maintidoc.elements "
                "WHERE authorized_access_groups && %s::text[] "
                "AND (%s::text IS NULL OR document_id=%s)",
                (list(groups), document_id, document_id)).fetchone()["n"]

    def aliases(self, groups, document_id=None):
        with self.store.connection() as conn:
            rows = conn.execute(
                "SELECT element_id,extracted_evidence FROM maintidoc.elements "
                "WHERE element_role='logical_figure' AND authorized_access_groups && %s::text[] "
                "AND (%s::text IS NULL OR document_id=%s)",
                (list(groups), document_id, document_id)).fetchall()
        return {child: row["element_id"] for row in rows
                for child in row["extracted_evidence"].get("component_element_ids", [])}

    def hydrate(self, evidence_ids, groups):
        if not evidence_ids or not groups:
            return {}
        with self.store.connection() as conn:
            rows = conn.execute(
                "SELECT e.*,d.source_filename,d.fingerprint,d.metadata AS document_metadata,"
                "v.asset_path AS visual_asset_path,v.input_sha256 AS visual_asset_sha256 "
                "FROM maintidoc.elements e JOIN maintidoc.documents d USING(document_id) "
                "LEFT JOIN maintidoc.visual_vectors v ON v.element_id=e.element_id AND v.model_key=%s "
                "WHERE e.element_id=ANY(%s::text[]) AND e.authorized_access_groups && %s::text[]",
                (self.visual_key, list(evidence_ids), list(groups))).fetchall()
            descriptions = conn.execute(
                "SELECT s.element_id,d.generated_output,d.model_key,d.prompt_version "
                "FROM maintidoc.description_sources s JOIN maintidoc.descriptions d USING(cache_key) "
                "JOIN maintidoc.elements e ON e.element_id=s.element_id "
                "WHERE s.element_id=ANY(%s::text[]) AND d.model_key=%s "
                "AND e.authorized_access_groups && %s::text[] ORDER BY d.cache_key",
                (list(evidence_ids), self.description_key, list(groups))).fetchall()
        # La connexion est déjà fermée ici.
        output = {row["element_id"]: {
            **dict(row), "evidence_id": row["element_id"], "generated_descriptions": []
        } for row in rows}
        for row in descriptions:
            output[row["element_id"]]["generated_descriptions"].append({
                "output": row["generated_output"], "model_key": row["model_key"],
                "prompt_version": row["prompt_version"], "provenance": "generated_secondary_unverified",
            })
        return output

    @staticmethod
    def asset(evidence):
        relative = evidence.get("visual_asset_path")
        if not relative:
            return None
        profile = evidence["document_metadata"]["profile_id"]
        root = (PROJECT_ROOT / "data/processed" / evidence["fingerprint"][:16] / profile).resolve()
        if not root.is_relative_to((PROJECT_ROOT / "data/processed").resolve()):
            raise ValueError("Profil documentaire hors du projet.")
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Asset source absent ou hors du document.")
        if sha256(path.read_bytes()).hexdigest() != evidence["visual_asset_sha256"]:
            raise ValueError("Empreinte de l'asset source invalide.")
        return path
