"""Recherches indépendantes par espace, prêtes pour une future fusion par rangs."""
from .embeddings import BGEEncoder, ClipEncoder, bge_identity, load_registry, visual_identity
from .store import VectorStore
from .vectors import content_hash


def compact_results(results):
    fields = ["rank", "element_id", "vector_id", "page_number", "element_type", "element_role",
              "caption", "extraction_status", "source_filename", "fingerprint", "score",
              "score_type", "modality", "space_id", "representation"]
    return [{**{key: result.get(key) for key in fields},
             "excerpt": result.get("content_text", "")[:350],
             "source_metadata": result["metadata"],
             "asset_path": result.get("asset_path") or result["metadata"].get("asset_path")}
            for result in results]


class Retriever:
    def __init__(self, registry=None, store=None, *, bge_client_factory=None):
        self.registry = registry or load_registry()
        self.store = store or VectorStore()
        self.bge_client_factory = bge_client_factory
        self.text_key = content_hash(bge_identity(self.registry))
        self.visual_key = content_hash(visual_identity(self.registry))

    def text(self, query, access_groups, *, top_k=5, document_id=None):
        return self._text(query, access_groups, top_k, document_id, None)

    def table(self, query, access_groups, *, top_k=5, document_id=None):
        return self._text(query, access_groups, top_k, document_id, "table")

    def _text(self, query, access_groups, top_k, document_id, element_type):
        encoder = (BGEEncoder(self.registry, client=self.bge_client_factory())
                   if self.bge_client_factory else BGEEncoder(self.registry))
        try:
            vector = encoder.encode([query])[0]
            return self.store.search(vector, self.text_key, access_groups, kind="text",
                                     top_k=top_k, document_id=document_id, element_type=element_type)
        finally:
            encoder.close()

    def text_to_image(self, query, access_groups, *, top_k=5, document_id=None):
        return self._visual([query], "text", access_groups, top_k, document_id)

    def image_to_image(self, image_path, access_groups, *, top_k=5, document_id=None):
        return self._visual([image_path], "image", access_groups, top_k, document_id)

    def _visual(self, values, kind, access_groups, top_k, document_id):
        encoder = ClipEncoder(self.registry, kind)
        try:
            vector = encoder.encode(values)[0]
            return self.store.search(vector, self.visual_key, access_groups, kind="visual",
                                     top_k=top_k, document_id=document_id)
        finally:
            encoder.close()

    def rankings_many(self, questions, access_groups, *, image_paths=None, document_id=None,
                      text_candidates=5, table_candidates=3, visual_candidates=3,
                      image_candidates=3, multimodal=True):
        """Mutualiser les encodeurs P3 ; fermer tous les modèles avant de retourner."""
        image_paths = image_paths or [None] * len(questions)
        if len(image_paths) != len(questions):
            raise ValueError("Nombre d'images incohérent.")
        output = [{"text": [], "table": [], "visual": [], "image": []} for _ in questions]
        runtime = {}
        if not questions:
            return output, runtime
        encoder = BGEEncoder(self.registry)
        try:
            vectors = []
            for start in range(0, len(questions), 2):
                vectors.extend(encoder.encode(questions[start:start+2]))
            runtime["bge"] = {"calls": encoder.calls, "cpu_fallbacks": encoder.cpu_fallbacks}
        finally:
            encoder.close()
        for i, vector in enumerate(vectors):
            output[i]["text"] = self.store.search(vector, self.text_key, access_groups, top_k=text_candidates,
                                                   document_id=document_id, kind="text")
            output[i]["table"] = self.store.search(vector, self.text_key, access_groups, top_k=table_candidates,
                                                    document_id=document_id, kind="text", element_type="table")
        if multimodal:
            encoder = ClipEncoder(self.registry, "text")
            try:
                vectors = encoder.encode(questions)
                runtime["clip_text"] = encoder.evidence()
            finally:
                encoder.close()
            for i, vector in enumerate(vectors):
                output[i]["visual"] = self.store.search(
                    vector, self.visual_key, access_groups, top_k=visual_candidates,
                    document_id=document_id, kind="visual")
            paths = list(dict.fromkeys(str(path) for path in image_paths if path is not None))
            if paths:
                encoder = ClipEncoder(self.registry, "image")
                try:
                    vectors = encoder.encode(paths)
                    runtime["clip_image"] = encoder.evidence()
                finally:
                    encoder.close()
                mapped = dict(zip(paths, vectors))
                for i, path in enumerate(image_paths):
                    if path is not None:
                        output[i]["image"] = self.store.search(
                            mapped[str(path)], self.visual_key, access_groups,
                            top_k=image_candidates, document_id=document_id, kind="visual")
        return output, runtime
