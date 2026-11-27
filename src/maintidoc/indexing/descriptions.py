"""Descriptions visuelles séparées des preuves sources et cache adressé par contenu."""
from pathlib import Path
import base64
import json
import time

from maintidoc.config import PROJECT_ROOT
from .embeddings import OllamaClient, description_identity
from .vectors import content_hash

PROMPT_VERSION = "maintidoc-description-fr-v1"
GENERATION_OPTIONS = {"num_ctx": 4096, "num_predict": 512, "temperature": 0, "seed": 42}
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "description_fr": {"type": "string"},
        "visible_labels": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "uncertainties": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["description_fr", "visible_labels", "uncertainties"],
    "additionalProperties": False,
}


def validate_description(output):
    if not isinstance(output, dict) or set(output) != set(OUTPUT_SCHEMA["required"]):
        raise ValueError("Description JSON invalide.")
    if not isinstance(output["description_fr"], str) or not output["description_fr"].strip():
        raise ValueError("Description vide.")
    if any(not isinstance(output[key], list) or
           any(not isinstance(item, str) for item in output[key])
           for key in ["visible_labels", "uncertainties"]):
        raise ValueError("Libellés ou incertitudes invalides.")
    return output


class QwenDescriber:
    def __init__(self, registry, client=None):
        self.registry = registry
        self.client = client or OllamaClient()
        self.model = registry["qwen"]
        self.prompt = (PROJECT_ROOT / "prompts/describe_visual_fr_v1.txt").read_text(encoding="utf-8")
        self.model_key = content_hash(description_identity(registry))
        self.prompt_sha256 = content_hash(self.prompt.encode("utf-8"))
        self.requested = False
        self.generated = 0
        self.cache_hits = 0
        self.runtime_samples = []

    def describe(self, asset_path, cache_dir):
        asset_path = Path(asset_path)
        asset_sha = content_hash(asset_path.read_bytes())
        cache_key = content_hash([asset_sha, self.model_key, self.prompt_sha256,
                                  PROMPT_VERSION, GENERATION_OPTIONS])
        path = Path(cache_dir) / f"{cache_key}.json"
        if path.is_file():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached["cache_key"] != cache_key or cached["asset_sha256"] != asset_sha:
                raise ValueError("Cache de description incompatible.")
            validate_description(cached["output"])
            self.cache_hits += 1
            return cached, True
        self.client.verify_identity(self.model)
        self.client.require_exclusive(self.model["identifier"])
        started = time.perf_counter()
        self.requested = True
        response = self.client.request("/api/chat", {
            "model": self.model["identifier"],
            "messages": [{"role": "user", "content": self.prompt,
                          "images": [base64.b64encode(asset_path.read_bytes()).decode("ascii")]}],
            "format": OUTPUT_SCHEMA, "stream": False, "think": False,
            "options": GENERATION_OPTIONS, "keep_alive": "5m",
        })
        if response.get("done_reason") == "length":
            raise RuntimeError("Description tronquée par la limite de sortie ; aucun résultat mis en cache.")
        output = validate_description(json.loads(response["message"]["content"]))
        self.runtime_samples.extend(self.client.active_models())
        evidence = {key: response.get(key) for key in [
            "model", "done", "done_reason", "total_duration", "load_duration",
            "prompt_eval_count", "eval_count", "eval_duration"]}
        evidence.update({"options": GENERATION_OPTIONS, "wall_seconds": round(time.perf_counter() - started, 3)})
        cached = {
            "cache_key": cache_key, "asset_sha256": asset_sha, "model_key": self.model_key,
            "prompt_sha256": self.prompt_sha256, "prompt_version": PROMPT_VERSION,
            "output": output, "generation_evidence": evidence,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
        self.generated += 1
        return cached, False

    def close(self):
        if self.requested:
            self.client.unload(self.model["identifier"])
        self.client.close()
