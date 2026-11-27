"""Génération locale bornée et validation structurelle des citations."""
import json
import re
import time

from pydantic import ValidationError

from maintidoc.config import PROJECT_ROOT
from maintidoc.indexing.embeddings import OllamaClient
from maintidoc.indexing.resources import ResourceMonitor
from maintidoc.indexing.vectors import content_hash
from .grounding import missing_subject, refusal_as_answer, quote_error, answer_number_error
from .context import source_asset_path
from .schemas import AnswerDraft, RAGAnswer, ResolvedCitation, generation_schema

PROMPT_VERSION = "maintidoc-rag-fr-v3"


class CitationValidationError(ValueError):
    pass


def safe_answer(reason, *, clarification=None):
    return RAGAnswer(
        status="needs_clarification" if clarification else "insufficient_evidence",
        answer=("La demande nécessite une précision." if clarification else
                "Les éléments autorisés disponibles ne permettent pas une réponse suffisamment étayée."),
        citations=[], uncertainties=[reason], clarification_question=clarification, proposed_action=None,
    )


def resolve_citations(draft, context, access_groups):
    allowed = context.bindings
    supplied = {i["evidence_id"] for i in context.image_info if i.get("evidence_id")}
    citations = []
    rebound = False
    for citation in draft.citations:
        item = allowed.get(citation.evidence_id)
        if item is None:
            raise CitationValidationError("citation_not_in_selected_context")
        if not set(access_groups) & set(item["authorized_access_groups"]):
            raise CitationValidationError("unauthorized_citation")
        if citation.claim_type == "visual_observation" and citation.evidence_id not in supplied:
            raise CitationValidationError("visual_observation_without_original_image")
        error = quote_error(citation, item)
        if error == "quote_not_in_primary_evidence" and citation.claim_type == "documented_fact":
            # Corriger seulement une liaison d'ID, jamais le texte ni le périmètre.
            matches = [(eid, row) for eid, row in allowed.items()
                       if set(access_groups) & set(row["authorized_access_groups"])
                       and quote_error(citation, row) is None]
            if len(matches) == 1:
                eid, item = matches[0]
                citation = citation.model_copy(update={"evidence_id": eid})
                rebound = True
                error = None
        if error:
            raise CitationValidationError(error)
        citations.append(ResolvedCitation(
            **citation.model_dump(), document_id=item["document_id"],
            document_name=item["source_filename"], page_number=item["page_number"],
            element_type=item["element_type"], extraction_status=item["extraction_status"],
            asset_path=source_asset_path(item),
        ))
    claim_text = draft.answer + " " + " ".join(c.claim for c in draft.citations)
    for identifier in re.findall(r"\b[0-9a-f]{32}\b", claim_text):
        if identifier not in allowed:
            raise CitationValidationError("unretrieved_identifier_in_answer")
    trusted_pages = {item["page_number"] for item in allowed.values()}
    for number in re.findall(r"\bpage\s+(\d+)\b", claim_text, flags=re.I):
        if int(number) not in trusted_pages:
            raise CitationValidationError("unretrieved_page_in_answer")
    # Une prose qui attribuait un fait au mauvais tableau ne reste pas après correction.
    effective_answer = " ".join(dict.fromkeys(c.claim for c in citations)) if rebound else draft.answer
    effective_draft = draft.model_copy(update={"answer": effective_answer})
    if answer_number_error(effective_draft):
        raise CitationValidationError(answer_number_error(effective_draft))
    uncertainties = list(draft.uncertainties)
    if any(c.extraction_status == "partial" for c in citations):
        warning = "Un tableau cité est partiellement extrait ; les cellules absentes ne sont pas reconstituées."
        if warning not in uncertainties:
            uncertainties.append(warning)
    answer_text = effective_answer
    if not citations and draft.status != "answered":
        # Une abstention ne doit pas exposer des faits sans citation. Sortie brute conservée.
        answer_text = safe_answer("", clarification=draft.clarification_question).answer
    if draft.status == "answered" and (missing_subject(context) or refusal_as_answer(draft) or all(c.claim_type == "hypothesis" for c in draft.citations)):
        return safe_answer("La question ou les affirmations ne disposent pas de preuves primaires suffisantes.")
    return RAGAnswer(status=draft.status, answer=answer_text, citations=citations,
                     uncertainties=uncertainties, clarification_question=draft.clarification_question,
                     proposed_action=None)


class GeneratorSession:
    """Réutilisable pour un lot préparé ; aucune lecture SQL pendant ses appels."""
    def __init__(self, registry, options, client=None):
        self.registry, self.options = registry, options
        self.client = client or OllamaClient(timeout=options.request_timeout_seconds)
        self.prompt = (PROJECT_ROOT / "prompts/rag_answer_fr_v3.txt").read_text(encoding="utf-8")
        self.repair_prompt = (PROJECT_ROOT / "prompts/rag_repair_fr_v1.txt").read_text(encoding="utf-8")
        self.requested = False
        self.identity_checked = False
        self.cleanup_error = None

    def generate(self, context, access_groups):
        if not context.bindings:
            return safe_answer("Aucune preuve autorisée sélectionnée."), {
                "model_calls": 0, "citation_validation": "not_applicable",
                "semantic_support": "not_evaluated",
            }
        if any(info.get("role") == "user_image_unverified" for info in context.image_info) and re.search(r"identifi|quel.{0,25}(?:equipement|équipement|machine)", context.question, flags=re.I):
            return safe_answer("Image non authentifiée : identification documentaire insuffisante.", clarification="Pouvez-vous fournir une référence lisible ou une vue légendée de l’équipement ?"), {"model_calls":0,"citation_validation":"not_applicable","semantic_support":"unverified_image_identity"}
        if missing_subject(context):
            return safe_answer("La référence demandée est absente des preuves primaires sélectionnées."), {"model_calls":0,"citation_validation":"not_applicable","semantic_support":"explicit_subject_absent","prompt_version":PROMPT_VERSION}
        attempts = []
        answer = None
        previous = None
        with ResourceMonitor() as monitor:
            for attempt in range(self.options.max_generation_attempts):
                try:
                    if not self.identity_checked:
                        self.client.verify_identity(self.registry["qwen"])
                        self.client.require_exclusive(self.registry["qwen"]["identifier"])
                        self.identity_checked = True
                    messages = [{"role": "system", "content": self.prompt}]
                    content = json.dumps(context.payload(), ensure_ascii=False, separators=(",", ":"))
                    if previous is not None:
                        content += "\n" + self.repair_prompt + "\n" + json.dumps(previous, ensure_ascii=False)
                    user_message = {"role": "user", "content": content}
                    if context.images:
                        user_message["images"] = context.images
                    messages.append(user_message)
                    self.requested = True
                    started = time.perf_counter()
                    response = self.client.request("/api/chat", {
                        "model": self.registry["qwen"]["identifier"], "messages": messages,
                        "stream": False, "think": False, "keep_alive": "5m",
                        "format": generation_schema(context.bindings),
                        "options": {"num_ctx": self.options.num_ctx, "num_predict": self.options.num_predict,
                                    "temperature": self.options.temperature, "seed": self.options.seed},
                    })
                    raw = response["message"]["content"]
                    record = {key: response.get(key) for key in [
                        "model", "done_reason", "prompt_eval_count", "eval_count",
                        "total_duration", "load_duration", "eval_duration"]}
                    record.update({"attempt": attempt+1, "wall_seconds": round(time.perf_counter()-started, 3),
                                   "raw_output": raw})
                    attempts.append(record)
                    if response.get("done_reason") == "length":
                        raise ValueError("truncated_output")
                    draft = AnswerDraft.model_validate_json(raw)
                    candidate = resolve_citations(draft, context, access_groups)
                    if candidate.status == "answered":
                        for citation in candidate.citations:
                            error = quote_error(citation, context.bindings[citation.evidence_id], require_quote=True)
                            if error:raise CitationValidationError(error)
                    record["citation_rebindings"] = [{"from": old.evidence_id, "to": new.evidence_id, "basis": "unique_primary_quote_in_selected_authorized_context"} for old, new in zip(draft.citations, candidate.citations) if old.evidence_id != new.evidence_id]
                    answer = candidate
                    record["validation"] = "passed"
                    break
                except (ValidationError, CitationValidationError, ValueError, KeyError) as exc:
                    code = type(exc).__name__
                    if attempts:
                        attempts[-1]["validation"] = "rejected"
                        attempts[-1]["error_type"] = code
                        if isinstance(exc, CitationValidationError):attempts[-1]["rejection_code"] = str(exc)
                    previous = {"error_type": code, "validation_code": str(exc) if isinstance(exc, CitationValidationError) else "invalid_output", "previous_output": attempts[-1]["raw_output"][:700]
                                if attempts and "raw_output" in attempts[-1] else ""}
                except Exception as exc:
                    attempts.append({"attempt": attempt+1, "error_type": type(exc).__name__,
                                     "validation": "model_error"})
                    break
        if answer is None:
            answer = safe_answer("Le modèle n'a pas produit une sortie structurellement validée dans les limites prévues.")
        return answer, {
            "model_calls": len(attempts), "attempts": attempts,
            "citation_validation": "passed" if answer.citations or (
                attempts and attempts[-1].get("validation") == "passed") else "safe_fallback",
            "semantic_support": "primary_quote_and_numeric_checks; semantic_entailment_not_proven",
            "resources": monitor.evidence(), "prompt_version": PROMPT_VERSION,
            "prompt_sha256": content_hash(self.prompt.encode("utf-8")),
            "model_identifier": self.registry["qwen"]["identifier"],
            "model_digest": self.registry["qwen"]["digest"],
            "generation_settings": {
                "num_ctx": self.options.num_ctx, "num_predict": self.options.num_predict,
                "temperature": self.options.temperature, "seed": self.options.seed,
                "max_generation_attempts": self.options.max_generation_attempts,
            },
            "original_images_supplied": len(context.images),
        }

    def close(self):
        try:
            if self.requested:
                self.client.unload(self.registry["qwen"]["identifier"])
        except Exception as exc:
            self.cleanup_error = type(exc).__name__
        finally:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
