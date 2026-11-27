"""Stockage PGVector et recherches exactes avec ACL avant LIMIT."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from maintidoc.config import PROJECT_ROOT, load_settings
from maintidoc.db import connect
from .vectors import content_hash, validate_vector


class ModelMismatchError(ValueError):
    pass


class VectorStore:
    def __init__(self, settings=None):
        self.settings = settings or load_settings()

    @contextmanager
    def connection(self):
        with connect(self.settings) as conn:
            register_vector(conn)
            conn.row_factory = dict_row
            yield conn

    def initialize(self):
        sql = (PROJECT_ROOT / "scripts/002_p3_schema.sql").read_text(encoding="utf-8")
        with self.connection() as conn:
            conn.execute(sql)

    def register_model(self, identity):
        key = content_hash(identity)
        with self.connection() as conn:
            conn.execute("INSERT INTO maintidoc.models(model_key,dimension,identity) VALUES(%s,%s,%s) "
                         "ON CONFLICT(model_key) DO NOTHING",
                         (key, identity.get("dimension"), Jsonb(identity)))
            saved = conn.execute("SELECT identity FROM maintidoc.models WHERE model_key=%s", (key,)).fetchone()
            if saved["identity"] != identity:
                raise ModelMismatchError("Identité de modèle incompatible.")
        return key

    def assert_model(self, model_key, dimension):
        with self.connection() as conn:
            row = conn.execute("SELECT dimension FROM maintidoc.models WHERE model_key=%s", (model_key,)).fetchone()
        if row is None or row["dimension"] != dimension:
            raise ModelMismatchError("Espace vectoriel inconnu ou dimension incompatible.")

    def upsert_corpus(self, corpus):
        manifest = corpus["manifest"]
        doc_meta = {k: manifest[k] for k in [
            "document_version", "profile_id", "document_kind", "equipment_family", "authorized_access_groups"]}
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO maintidoc.documents VALUES(%s,%s,%s,%s) "
                "ON CONFLICT(document_id) DO UPDATE SET source_filename=EXCLUDED.source_filename, metadata=EXCLUDED.metadata",
                (manifest["document_id"], manifest["sha256"], manifest["source_filename"], Jsonb(doc_meta)))
            for entry in corpus["elements"]:
                m = entry["metadata"]
                conn.execute(
                    "INSERT INTO maintidoc.elements VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                    "ON CONFLICT(element_id) DO UPDATE SET metadata=EXCLUDED.metadata, source_text=EXCLUDED.source_text, "
                    "extracted_evidence=EXCLUDED.extracted_evidence, caption=EXCLUDED.caption, "
                    "authorized_access_groups=EXCLUDED.authorized_access_groups, extraction_status=EXCLUDED.extraction_status, "
                    "asset_path=EXCLUDED.asset_path",
                    (m["element_id"], m["document_id"], m["page_number"], m["element_type"], m["element_role"],
                     m["extraction_status"], m["caption"], m["asset_path"], m["authorized_access_groups"],
                     Jsonb(m), entry["source_text"], Jsonb(entry["extracted_evidence"])))

    def upsert_description(self, element_id, description):
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO maintidoc.descriptions VALUES(%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(cache_key) DO NOTHING",
                (description["cache_key"], element_id, description["model_key"],
                 description["asset_sha256"], description["prompt_sha256"], description["prompt_version"],
                 Jsonb(description["output"]), Jsonb(description["generation_evidence"])))
            conn.execute("INSERT INTO maintidoc.description_sources VALUES(%s,%s) ON CONFLICT DO NOTHING",
                         (description["cache_key"], element_id))

    @staticmethod
    def vector_id(element_id, model_key, representation):
        return content_hash([element_id, model_key, representation])

    def is_cached(self, kind, vector_id, input_sha256):
        table = {"text": "maintidoc.text_vectors", "visual": "maintidoc.visual_vectors"}[kind]
        with self.connection() as conn:
            # table provient exclusivement de la liste constante ci-dessus.
            return conn.execute(f"SELECT 1 FROM {table} WHERE vector_id=%s AND input_sha256=%s",
                                (vector_id, input_sha256)).fetchone() is not None

    def upsert_text(self, record, model_key, vector):
        self.assert_model(model_key, 1024)
        vector = validate_vector(vector, 1024)
        vid = self.vector_id(record["element_id"], model_key, record["representation"])
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO maintidoc.text_vectors VALUES(%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(vector_id) DO UPDATE SET input_sha256=EXCLUDED.input_sha256, "
                "content_text=EXCLUDED.content_text,provenance=EXCLUDED.provenance,embedding=EXCLUDED.embedding",
                (vid, record["element_id"], model_key, record["representation"], record["input_sha256"],
                 record["text"], Jsonb(record["provenance"]), vector))

    def upsert_visual(self, entry, model_key, vector):
        self.assert_model(model_key, 512)
        vector = validate_vector(vector, 512)
        m = entry["metadata"]
        vid = self.vector_id(m["element_id"], model_key, "visual")
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO maintidoc.visual_vectors VALUES(%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT(vector_id) DO UPDATE SET input_sha256=EXCLUDED.input_sha256, "
                "asset_path=EXCLUDED.asset_path,provenance=EXCLUDED.provenance,embedding=EXCLUDED.embedding",
                (vid, m["element_id"], model_key, entry["visual_asset_sha256"], entry["visual_asset_path"],
                 Jsonb({"kind": "original_visual_crop", "source_role": m["element_role"],
                        "component_element_ids": entry["extracted_evidence"].get("component_element_ids", []),
                        "extraction_status": m["extraction_status"]}), vector))

    def search(self, vector, model_key, access_groups, *, kind="text", element_type=None,
               document_id=None, top_k=5):
        dimension = {"text": 1024, "visual": 512}[kind]
        self.assert_model(model_key, dimension)
        vector = validate_vector(vector, dimension)
        if not access_groups:
            return []
        if not 1 <= top_k <= 100:
            raise ValueError("top_k doit être entre 1 et 100.")
        table = {"text": "maintidoc.text_vectors", "visual": "maintidoc.visual_vectors"}[kind]
        extra = "v.content_text,v.representation" if kind == "text" else "v.asset_path,'visual'::text AS representation"
        sql = (
            "WITH authorized AS (SELECT v.vector_id,e.element_id,e.page_number,e.element_type,e.element_role,e.caption,"
            "e.extraction_status,e.metadata,e.extracted_evidence,d.source_filename,d.fingerprint,"
            f"{extra},v.embedding <=> %s::vector AS distance "
            f"FROM {table} v JOIN maintidoc.elements e ON e.element_id=v.element_id "
            "JOIN maintidoc.documents d ON d.document_id=e.document_id "
            "WHERE v.model_key=%s AND e.authorized_access_groups && %s::text[] "
            "AND (%s::text IS NULL OR e.element_type=%s) "
            "AND (%s::text IS NULL OR e.document_id=%s)), "
            "best_per_element AS (SELECT DISTINCT ON(element_id) * FROM authorized "
            "ORDER BY element_id,distance,vector_id) "
            "SELECT *,1-distance AS score FROM best_per_element ORDER BY distance,vector_id LIMIT %s"
        )
        with self.connection() as conn:
            rows = conn.execute(sql, (vector, model_key, list(access_groups),
                                     element_type, element_type, document_id, document_id, top_k)).fetchall()
        return [{**dict(row), "rank": rank, "score": float(row["score"]), "space_id": model_key,
                 "score_type": "cosine_similarity", "modality": kind}
                for rank, row in enumerate(rows, 1)]

    def counts(self, document_id):
        with self.connection() as conn:
            base = conn.execute(
                "SELECT element_type,element_role,count(*) AS count FROM maintidoc.elements "
                "WHERE document_id=%s GROUP BY 1,2 ORDER BY 1,2", (document_id,)).fetchall()
            output = {"elements_by_type_role": [dict(r) for r in base]}
            for key, table in [("text_vectors", "text_vectors"), ("visual_vectors", "visual_vectors"),
                               ("descriptions", "description_sources")]:
                output[key] = conn.execute(
                    f"SELECT count(*) AS count FROM maintidoc.{table} v "
                    "JOIN maintidoc.elements e ON e.element_id=v.element_id WHERE e.document_id=%s",
                    (document_id,)).fetchone()["count"]
            output["text_vectors_by_type_provenance"] = [dict(row) for row in conn.execute(
                "SELECT e.element_type,e.element_role,v.representation,count(*) AS count "
                "FROM maintidoc.text_vectors v JOIN maintidoc.elements e USING(element_id) "
                "WHERE e.document_id=%s GROUP BY 1,2,3 ORDER BY 1,2,3", (document_id,)).fetchall()]
            output["visual_vectors_by_type_role"] = [dict(row) for row in conn.execute(
                "SELECT e.element_type,e.element_role,count(*) AS count "
                "FROM maintidoc.visual_vectors v JOIN maintidoc.elements e USING(element_id) "
                "WHERE e.document_id=%s GROUP BY 1,2 ORDER BY 1,2", (document_id,)).fetchall()]
        return output
