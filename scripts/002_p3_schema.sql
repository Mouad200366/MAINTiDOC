-- P3 : DDL additif, sans suppression ni index approximatif.
CREATE SCHEMA IF NOT EXISTS maintidoc;
CREATE TABLE IF NOT EXISTS maintidoc.documents (
    document_id text PRIMARY KEY,
    fingerprint text NOT NULL,
    source_filename text NOT NULL,
    metadata jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS maintidoc.models (
    model_key text PRIMARY KEY,
    dimension integer,
    identity jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS maintidoc.elements (
    element_id text PRIMARY KEY,
    document_id text NOT NULL REFERENCES maintidoc.documents(document_id),
    page_number integer NOT NULL CHECK (page_number >= 1),
    element_type text NOT NULL CHECK (element_type IN ('text','image','table')),
    element_role text NOT NULL,
    extraction_status text NOT NULL,
    caption text,
    asset_path text,
    authorized_access_groups text[] NOT NULL CHECK (cardinality(authorized_access_groups) > 0),
    metadata jsonb NOT NULL,
    source_text text,
    extracted_evidence jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS maintidoc.descriptions (
    cache_key text PRIMARY KEY,
    element_id text NOT NULL REFERENCES maintidoc.elements(element_id),
    model_key text NOT NULL REFERENCES maintidoc.models(model_key),
    asset_sha256 text NOT NULL,
    prompt_sha256 text NOT NULL,
    prompt_version text NOT NULL,
    generated_output jsonb NOT NULL,
    generation_evidence jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS maintidoc.text_vectors (
    vector_id text PRIMARY KEY,
    element_id text NOT NULL REFERENCES maintidoc.elements(element_id),
    model_key text NOT NULL REFERENCES maintidoc.models(model_key),
    representation text NOT NULL,
    input_sha256 text NOT NULL,
    content_text text NOT NULL,
    provenance jsonb NOT NULL,
    embedding vector(1024) NOT NULL,
    UNIQUE(element_id, model_key, representation)
);
CREATE TABLE IF NOT EXISTS maintidoc.visual_vectors (
    vector_id text PRIMARY KEY,
    element_id text NOT NULL REFERENCES maintidoc.elements(element_id),
    model_key text NOT NULL REFERENCES maintidoc.models(model_key),
    input_sha256 text NOT NULL,
    asset_path text NOT NULL,
    provenance jsonb NOT NULL,
    embedding vector(512) NOT NULL,
    UNIQUE(element_id, model_key)
);
CREATE TABLE IF NOT EXISTS maintidoc.description_sources (
    cache_key text NOT NULL REFERENCES maintidoc.descriptions(cache_key),
    element_id text NOT NULL REFERENCES maintidoc.elements(element_id),
    PRIMARY KEY(cache_key,element_id)
);
