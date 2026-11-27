"""Encodeurs réels, identités verrouillées et libération explicite des modèles."""
from pathlib import Path
from hashlib import file_digest
from importlib.metadata import version
import gc
import json
import time

import httpx

from maintidoc.config import PROJECT_ROOT
from .store import ModelMismatchError
from .vectors import content_hash, preprocess_text, validate_vector

PREPROCESSING = "strip-no-prefix-no-truncation+l2/v1"


def load_registry(path=None):
    registry = json.loads((Path(path) if path else PROJECT_ROOT / "config/models.json").read_text(encoding="utf-8"))
    if any(version(name) != expected for name, expected in registry["library_versions"].items()):
        raise ModelMismatchError("Versions des bibliothèques différentes du profil verrouillé.")
    return registry


def bge_identity(registry):
    model = registry["bge"]
    return {"family": "bge-m3", "identifier": model["identifier"], "digest": model["digest"],
            "dimension": 1024, "preprocessing": PREPROCESSING}


def visual_identity(registry):
    return {"family": "clip-aligned", "dimension": 512, "preprocessing": "PIL-RGB+SentenceTransformer+l2/v1",
            "image_identifier": registry["clip_image"]["identifier"],
            "image_revision": registry["clip_image"]["revision"],
            "text_identifier": registry["clip_text"]["identifier"],
            "text_revision": registry["clip_text"]["revision"],
            "sentence_transformers_version": registry["sentence_transformers_version"],
            "library_versions": registry.get("library_versions", {})}


def description_identity(registry):
    model = registry["qwen"]
    return {"family": "qwen3-vl-description", "identifier": model["identifier"],
            "digest": model["digest"], "dimension": None}


class OllamaClient:
    def __init__(self, *, transport=None, timeout=600):
        self.client = httpx.Client(base_url="http://127.0.0.1:11434", transport=transport,
                                   timeout=timeout, trust_env=False)

    def request(self, endpoint, payload=None):
        response = self.client.get(endpoint) if payload is None else self.client.post(endpoint, json=payload)
        response.raise_for_status()
        data = response.json()
        if data.get("error"):
            raise RuntimeError(data["error"])
        return data

    def verify_identity(self, model):
        found = next((m for m in self.request("/api/tags")["models"] if m["name"] == model["identifier"]), None)
        if found is None or found["digest"] != model["digest"]:
            raise ModelMismatchError("Le tag Ollama ne correspond pas au digest verrouillé.")

    def active_models(self):
        return self.request("/api/ps")["models"]

    def require_exclusive(self, name):
        others = [m["name"] for m in self.active_models() if m["name"] != name]
        if others:
            raise RuntimeError("Un autre modèle Ollama est chargé ; traitement séquentiel requis.")

    def unload(self, name, embedding=False):
        payload = {"model": name, "keep_alive": 0}
        payload["input" if embedding else "messages"] = []
        self.request("/api/embed" if embedding else "/api/chat", payload)
        # Le déchargement du runner est asynchrone : attendre sa disparition effective.
        deadline = time.monotonic() + 30
        while any(m["name"] == name for m in self.active_models()):
            if time.monotonic() >= deadline:
                raise RuntimeError("Le modèle Ollama reste chargé après déchargement.")
            time.sleep(0.25)

    def close(self):
        self.client.close()


class BGEEncoder:
    dimension = 1024

    def __init__(self, registry, client=None):
        self.model = registry["bge"]
        self.client = client or OllamaClient()
        self.client.verify_identity(self.model)
        self.calls = 0
        self.cpu_fallbacks = []
        self.runtime_samples = []
        self.options = {"num_ctx": 8192}

    def encode(self, texts):
        values = [preprocess_text(text) for text in texts]
        if not values:
            return []
        self.client.require_exclusive(self.model["identifier"])
        payload = {"model": self.model["identifier"], "input": values, "truncate": False,
                   "keep_alive": "5m", "options": self.options}
        try:
            result = self.client.request("/api/embed", payload)
        except httpx.HTTPStatusError as exc:
            body = exc.response.text.lower()
            if exc.response.status_code != 500 or not any(w in body for w in ["memory", "cuda", "alloc"]):
                raise
            self.client.unload(self.model["identifier"], embedding=True)
            self.options = {**self.options, "num_gpu": 0}
            payload["options"] = self.options
            self.cpu_fallbacks.append({"reason": "Ollama memory/CUDA allocation error", "device": "cpu"})
            result = self.client.request("/api/embed", payload)
        self.calls += 1
        embeddings = result["embeddings"]
        if len(embeddings) != len(values):
            raise ValueError("Nombre de vecteurs Ollama inattendu.")
        self.runtime_samples.extend(self.client.active_models())
        return [validate_vector(vector, self.dimension) for vector in embeddings]

    def close(self):
        self.client.unload(self.model["identifier"], embedding=True)
        self.client.close()


_VERIFIED_LOCAL_MODELS = {}


def verify_local_files(root, item):
    files = item.get("files", [])
    if not files:
        raise ModelMismatchError("Empreintes du modèle local absentes du registre.")
    signature = []
    for record in files:
        path = (root / record["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ModelMismatchError("Fichier du modèle absent ou hors du modèle.")
        stat = path.stat()
        if stat.st_size != record["bytes"]:
            raise ModelMismatchError("Taille de fichier du modèle incorrecte.")
        signature.append((record["path"], stat.st_mtime_ns, stat.st_size, record["sha256"]))
    key = str(root)
    if _VERIFIED_LOCAL_MODELS.get(key) == signature:
        return
    for record in files:
        with (root / record["path"]).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                raise ModelMismatchError("Empreinte locale du modèle différente du verrou.")
    _VERIFIED_LOCAL_MODELS[key] = signature


class ClipEncoder:
    dimension = 512

    def __init__(self, registry, kind="image", device=None):
        import torch
        from sentence_transformers import SentenceTransformer
        self.torch = torch
        self.kind = kind
        item = registry["clip_image" if kind == "image" else "clip_text"]
        relative = Path(item["local_path"])
        if relative.is_absolute():
            raise ValueError("Chemin de modèle relatif au projet requis.")
        self.path = (PROJECT_ROOT / relative).resolve()
        if not self.path.is_relative_to(PROJECT_ROOT.resolve()) or not self.path.is_dir():
            raise ValueError("Modèle local absent.")
        verify_local_files(self.path, item)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cpu_fallbacks = []
        try:
            self.model = SentenceTransformer(str(self.path), device=self.device,
                                             local_files_only=True, trust_remote_code=False)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            self.device = "cpu"
            self.cpu_fallbacks.append({"reason": "CUDAOutOfMemoryError during model load", "device": "cpu"})
            self.model = SentenceTransformer(str(self.path), device="cpu",
                                             local_files_only=True, trust_remote_code=False)
        if self.model.get_embedding_dimension() != 512:
            raise ModelMismatchError("Dimension de l'encodeur CLIP incompatible.")
        self.calls = 0
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def encode(self, inputs):
        if not inputs:
            return []
        if self.kind == "image":
            from PIL import Image
            values = []
            for path in inputs:
                with Image.open(path) as image:
                    values.append(image.convert("RGB"))
        else:
            values = [preprocess_text(text) for text in inputs]
        try:
            try:
                vectors = self.model.encode(values, batch_size=1, normalize_embeddings=True,
                                            show_progress_bar=False, convert_to_numpy=True)
            except self.torch.cuda.OutOfMemoryError:
                self.model.to("cpu")
                self.device = "cpu"
                self.torch.cuda.empty_cache()
                self.cpu_fallbacks.append({"reason": "CUDAOutOfMemoryError", "device": "cpu"})
                vectors = self.model.encode(values, batch_size=1, normalize_embeddings=True,
                                            show_progress_bar=False, convert_to_numpy=True)
            self.calls += 1
            return [validate_vector(vector, 512) for vector in vectors]
        finally:
            if self.kind == "image":
                for image in values:
                    image.close()

    def evidence(self):
        return {"device": self.device, "calls": self.calls, "cpu_fallbacks": self.cpu_fallbacks,
                "torch_peak_allocated_bytes": self.torch.cuda.max_memory_allocated()
                if self.torch.cuda.is_available() else 0}

    def close(self):
        self.model.to("cpu")
        del self.model
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
