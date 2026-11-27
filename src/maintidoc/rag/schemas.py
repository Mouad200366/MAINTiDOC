"""Contrats Pydantic de P4 ; métadonnées de citations résolues par l'application."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Status = Literal["answered", "needs_clarification", "insufficient_evidence"]
ClaimType = Literal["documented_fact", "visual_observation", "hypothesis"]


class RAGOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    text_candidates: int = Field(default=5, ge=1, le=20)
    table_candidates: int = Field(default=3, ge=1, le=20)
    visual_candidates: int = Field(default=3, ge=1, le=20)
    image_candidates: int = Field(default=3, ge=1, le=20)
    max_evidence: int = Field(default=5, ge=1, le=10)
    max_context_chars: int = Field(default=7200, ge=1500, le=12000)
    max_images: int = Field(default=1, ge=0, le=2)
    max_image_side: int = Field(default=512, ge=224, le=768)
    num_ctx: int = Field(default=4096, ge=2048, le=8192)
    num_predict: int = Field(default=640, ge=128, le=1024)
    max_generation_attempts: int = Field(default=2, ge=1, le=2)
    request_timeout_seconds: int = Field(default=180, ge=15, le=300)
    temperature: float = Field(default=0.0, ge=0, le=0.2)
    seed: int = 42


class DraftCitation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    evidence_id: str = Field(min_length=1, max_length=80)
    claim: str = Field(min_length=1, max_length=700)
    claim_type: ClaimType
    source_quote: str | None = Field(default=None, max_length=700)


class AnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Status
    answer: str = Field(min_length=1, max_length=2400)
    citations: list[DraftCitation] = Field(max_length=8)
    uncertainties: list[str] = Field(max_length=10)
    clarification_question: str | None
    proposed_action: Literal[None]

    @model_validator(mode="after")
    def consistent_status(self):
        if self.status == "answered" and not self.citations:
            raise ValueError("Une réponse factuelle exige des citations.")
        if self.status == "needs_clarification" and not (
            self.clarification_question and self.clarification_question.strip()
        ):
            raise ValueError("Une question de clarification est requise.")
        if self.status != "needs_clarification" and self.clarification_question is not None:
            raise ValueError("Clarification hors du statut prévu.")
        return self


class ResolvedCitation(DraftCitation):
    document_id: str
    document_name: str
    page_number: int = Field(ge=1)
    element_type: Literal["text", "image", "table"]
    extraction_status: str
    asset_path: str | None


class RAGAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Status
    answer: str
    citations: list[ResolvedCitation]
    uncertainties: list[str]
    clarification_question: str | None
    proposed_action: Literal[None] = None


def generation_schema(evidence_ids):
    schema = AnswerDraft.model_json_schema()
    schema["$defs"]["DraftCitation"]["required"].append("source_quote")
    # Contraindre aussi la grammaire Ollama ; la validation applicative reste obligatoire.
    schema["$defs"]["DraftCitation"]["properties"]["evidence_id"]["enum"] = sorted(evidence_ids)
    # llama.cpp borne l'expansion des répétitions de chaînes. Les contraintes de
    # longueur restent appliquées par Pydantic et num_predict, pas par la grammaire.
    def compatible(value):
        if isinstance(value, dict):
            for key in ["minLength", "maxLength", "title"]:
                value.pop(key, None)
            for child in value.values():
                compatible(child)
        elif isinstance(value, list):
            for child in value:
                compatible(child)
    compatible(schema)
    return schema
