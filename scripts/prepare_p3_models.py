"""Préparer exclusivement les quatre modèles P3 et verrouiller leurs identités."""
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
import json
import struct
import time

from huggingface_hub import HfApi, snapshot_download

from maintidoc.config import PROJECT_ROOT
from maintidoc.indexing.embeddings import OllamaClient
from maintidoc.indexing.store import ModelMismatchError

HF_MODELS = [
    ("clip_image", "sentence-transformers/clip-ViT-B-32",
     "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f", "clip-image"),
    ("clip_text", "sentence-transformers/clip-ViT-B-32-multilingual-v1",
     "58edf8cada9e398793dca955574a48cbb7f18be2", "clip-multilingual"),
]
OLLAMA_MODELS = [("bge", "bge-m3:latest"), ("qwen", "qwen3-vl:4b-instruct-q4_K_M")]


def weight_details(root):
    output = []
    for path in sorted(root.rglob("*.safetensors")):
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(length))
        dtypes = sorted({value["dtype"] for key, value in header.items() if key != "__metadata__"})
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        output.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
                       "sha256": digest, "tensor_dtypes": dtypes})
    if not output:
        raise ValueError("Poids safetensors absents.")
    return output


def main():
    old_path = PROJECT_ROOT / "config/models.json"
    old = json.loads(old_path.read_text(encoding="utf-8")) if old_path.is_file() else {}
    registry = {"schema_version": 1, "sentence_transformers_version": version("sentence-transformers"),
                "library_versions": {name: version(name) for name in
                    ["torch", "torchvision", "sentence-transformers", "transformers"]}}
    client = OllamaClient(timeout=1200)
    try:
        registry["ollama_version"] = client.request("/api/version")["version"]
        for key, name in OLLAMA_MODELS:
            available = client.request("/api/tags")["models"]
            if not any(model["name"] == name for model in available):
                print(json.dumps({"pulling": name}), flush=True)
                result = client.request("/api/pull", {"model": name, "stream": False})
            tag = next(model for model in client.request("/api/tags")["models"] if model["name"] == name)
            if key in old and old[key]["digest"] != tag["digest"]:
                raise ModelMismatchError("Digest Ollama différent du verrou existant ; aucune substitution.")
            details = client.request("/api/show", {"model": name})
            license_text = details.get("license", "")
            spdx = ("MIT" if "Permission is hereby granted" in license_text else
                    "Apache-2.0" if "Apache License" in license_text and "Version 2.0" in license_text else
                    "not_identified")
            registry[key] = {
                "identifier": name, "digest": tag["digest"], "size_bytes": tag["size"],
                "quantization": tag.get("details", {}).get("quantization_level"),
                "parameter_size": tag.get("details", {}).get("parameter_size"),
                "license": spdx, "model_info": details.get("model_info", {}),
                "capabilities": details.get("capabilities"),
            }
    finally:
        client.close()
    api = HfApi(token=False)
    provisioning_path = PROJECT_ROOT / "results/p3_hf_provisioning.json"
    provisioning = json.loads(provisioning_path.read_text(encoding="utf-8")) if provisioning_path.is_file() else {}
    for key, name, revision, folder in HF_MODELS:
        relative = Path("models/huggingface") / folder / revision
        destination = PROJECT_ROOT / relative
        info = provisioning.get(name)
        if not info or info.get("revision") != revision or not destination.is_dir():
            metadata = api.model_info(name, revision=revision, files_metadata=True)
            files = [item for item in metadata.siblings
                     if not item.rfilename.startswith(("onnx/", "openvino/"))
                     and (item.rfilename.endswith((".json", ".txt", ".safetensors"))
                          or item.rfilename in {"README.md", "LICENSE"})]
            started = time.monotonic()
            snapshot_download(repo_id=name, revision=revision, local_dir=str(destination),
                              allow_patterns=[item.rfilename for item in files], token=False, max_workers=2)
            info = {
                "identifier": name, "revision": revision, "local_path": relative.as_posix(),
                "selected_download_bytes": sum(item.size or 0 for item in files),
                "license": (metadata.card_data or {}).get("license") or "not_declared_in_mirror",
                "download_seconds": round(time.monotonic() - started, 3),
            }
            provisioning[name] = info
        registry[key] = {**info, "identifier": name, "revision": revision,
                         "local_path": relative.as_posix(), "weights": weight_details(destination)}
        files = []
        for path in sorted(destination.rglob("*")):
            if not path.is_file() or ".cache" in path.parts or path.suffix not in {".json", ".txt", ".safetensors"}:
                continue
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            files.append({"path": path.relative_to(destination).as_posix(), "bytes": path.stat().st_size,
                          "sha256": digest})
        registry[key]["files"] = files
        if key == "clip_image":
            registry[key].update({"license_upstream": "MIT (OpenAI CLIP)",
                                 "license_upstream_source": "https://github.com/openai/CLIP/blob/main/LICENSE"})
    old_path.parent.mkdir(exist_ok=True)
    old_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    provisioning_path.write_text(json.dumps(provisioning, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"registry": "config/models.json",
                      "models": {key: registry[key]["identifier"] for key in ["bge", "qwen", "clip_image", "clip_text"]}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
