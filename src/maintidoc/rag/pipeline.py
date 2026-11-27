"""Préparer toutes les preuves avant le chargement Qwen ; aucun agent ni écriture SQL."""
from dataclasses import dataclass
from pathlib import Path
import re
import time

from maintidoc.indexing.embeddings import load_registry
from maintidoc.indexing.retrieval import Retriever, compact_results
from maintidoc.indexing.resources import ResourceMonitor
from .context import build_context, folded, needs_vision
from .fusion import reciprocal_rank_fusion, select_evidence
from .generation import GeneratorSession, safe_answer
from .repository import EvidenceRepository
from .schemas import RAGOptions


@dataclass
class PreparedRAG:
    question: str
    access_groups: list
    context: object | None
    diagnostics: dict
    preflight_answer: object | None = None


class MultimodalRAG:
    def __init__(self, options=None, registry=None, retriever=None, repository=None):
        self.options = options or RAGOptions()
        self.registry = registry if registry is not None else load_registry()
        self.retriever = retriever or Retriever(self.registry)
        self.repository = repository or EvidenceRepository(self.registry, self.retriever.store)

    def preflight(self, question, groups, image_path=None, document_id=None):
        if not isinstance(question, str) or not question.strip() or len(question) > 1200:
            return safe_answer("Question vide ou trop longue.", clarification="Pouvez-vous formuler une question précise et concise ?")
        if not groups or self.repository.visible_count(groups, document_id) == 0:
            return safe_answer("Aucune preuve accessible avec les groupes fournis.")
        if image_path is not None and not Path(image_path).is_file():
            return safe_answer("Image locale absente.", clarification="Pouvez-vous fournir une image locale lisible ?")
        text = folded(question)
        if image_path is None and needs_vision(question) and re.search(
                r"\b(ce|cette|cet|ceci|ici)\b", text) and not re.search(
                    r"(figure|tableau|table)\s*\d+", text):
            return safe_answer("Référence visuelle ambiguë, sans image jointe.",
                               clarification="De quelle figure ou de quel tableau s'agit-il ? Précisez son numéro ou joignez l'image.")
        return None

    def from_rankings(self, question, groups, rankings, *, image_path=None,
                      document_id=None, mode="multimodal", retrieval_diagnostics=None):
        if mode not in {"multimodal", "text_only"}:
            raise ValueError("Mode de récupération inconnu.")
        aliases = self.repository.aliases(groups, document_id)
        selected_channels = rankings if mode == "multimodal" else {
            key: rankings.get(key, []) for key in ["text", "table"]}
        fused = reciprocal_rank_fusion(selected_channels, self.options.rrf_k, aliases)
        evidence = self.repository.hydrate([row["evidence_id"] for row in fused], groups)
        # Ne jamais publier des identifiants d'une preuve refusée à l'hydratation.
        fused = [row for row in fused if row["evidence_id"] in evidence]
        clean_rankings = {
            name: [row for row in rows if aliases.get(row["element_id"], row["element_id"]) in evidence]
            for name, rows in selected_channels.items()
        }
        visual_needed = mode == "multimodal" and needs_vision(question, image_path)
        references = re.findall(r"\b(figure|tableau|table)\s*(\d+)", folded(question))
        preferred = []
        for row in fused:
            item = evidence[row["evidence_id"]]
            label = folded(item.get("extracted_evidence", {}).get("label") or item.get("caption") or "")
            if any(re.match(("figure" if kind == "figure" else "table") + r"\s*" + number + r"\b", label)
                   for kind, number in references):
                preferred.append(row["evidence_id"])
        selection_pool = fused
        if preferred:
            # Une référence explicite privilégie cette figure/table et les passages textuels ;
            # les autres candidats restent dans les diagnostics de recherche.
            preferred_pages = {(evidence[eid]["document_id"], evidence[eid]["page_number"]) for eid in preferred}
            selection_pool = [row for row in fused if row["evidence_id"] in preferred or
                              (evidence[row["evidence_id"]]["element_type"] == "text" and
                               (evidence[row["evidence_id"]]["document_id"], evidence[row["evidence_id"]]["page_number"]) in preferred_pages)]
        selected = select_evidence(selection_pool, evidence, clean_rankings, self.options.max_evidence,
                                   visual_needed, preferred_ids=preferred)
        context = build_context(question, selected, evidence, self.options, mode=mode,
                                image_path=image_path if mode == "multimodal" else None,
                                asset_loader=self.repository.asset)
        diagnostics = {
            "mode": mode, "rankings": {k: compact_results(v) for k,v in clean_rankings.items()},
            "rrf_k": self.options.rrf_k, "fusion": fused, "selected": selected,
            "retrieved_evidence_ids": sorted(evidence), "context": context.public_view(),
            "retrieval": retrieval_diagnostics or {},
            "database_reads_completed_before_generation": True,
        }
        if not context.bindings:
            return PreparedRAG(question, list(groups), context, diagnostics,
                               safe_answer("Aucune preuve autorisée n'a pu être incluse dans le contexte."))
        return PreparedRAG(question, list(groups), context, diagnostics)

    def prepare_many(self, questions, groups, *, image_paths=None, document_id=None, mode="multimodal"):
        image_paths = image_paths or [None]*len(questions)
        if len(image_paths) != len(questions):
            raise ValueError("Nombre d'images incohérent.")
        results, active = [None]*len(questions), []
        for index, (question, image) in enumerate(zip(questions, image_paths)):
            answer = self.preflight(question, groups, image, document_id)
            if answer:
                results[index] = PreparedRAG(question, list(groups), None, {
                    "mode": mode, "retrieved_evidence_ids": [], "preflight": True,
                    "database_reads_completed_before_generation": True}, answer)
            else:
                active.append(index)
        if active:
            with ResourceMonitor() as monitor:
                rankings, runtime = self.retriever.rankings_many(
                    [questions[i] for i in active], groups, image_paths=[image_paths[i] for i in active],
                    document_id=document_id, text_candidates=self.options.text_candidates,
                    table_candidates=self.options.table_candidates, visual_candidates=self.options.visual_candidates,
                    image_candidates=self.options.image_candidates, multimodal=mode == "multimodal")
                for index, ranking in zip(active, rankings):
                    results[index] = self.from_rankings(
                        questions[index], groups, ranking, image_path=image_paths[index],
                        document_id=document_id, mode=mode)
            timing = {"batch_questions": len(active), "resources": monitor.evidence(),
                      "encoder_runtime": runtime, "latency_scope": "shared retrieval batch, not independent per-question latency"}
            for index in active:
                results[index].diagnostics["retrieval"] = timing
        return results

    def answer_prepared(self, prepared, session=None):
        started = time.perf_counter()
        if prepared.preflight_answer:
            return {"response": prepared.preflight_answer.model_dump(), "diagnostics": {
                **prepared.diagnostics, "generation": {"model_calls": 0, "branch": "application_preflight",
                "citation_validation": "not_applicable", "semantic_support": "not_evaluated"},
                "answer_stage_seconds": round(time.perf_counter()-started, 3)}}
        owned = session is None
        session = session or GeneratorSession(self.registry, self.options)
        try:
            response, generation = session.generate(prepared.context, prepared.access_groups)
        finally:
            if owned:
                session.close()
        return {"response": response.model_dump(), "diagnostics": {
            **prepared.diagnostics, "generation": generation,
            "cleanup_error": session.cleanup_error,
            "answer_stage_seconds": round(time.perf_counter()-started, 3)}}

    def ask(self, question, groups, *, image_path=None, document_id=None, mode="multimodal"):
        started = time.perf_counter()
        prepared = self.prepare_many([question], groups, image_paths=[image_path],
                                     document_id=document_id, mode=mode)[0]
        result = self.answer_prepared(prepared)
        result["diagnostics"]["total_seconds"] = round(time.perf_counter()-started, 3)
        return result
