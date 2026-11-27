"""Validation commune des vecteurs de documents et de requêtes."""
from hashlib import sha256
import json

import numpy as np


def content_hash(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(value).hexdigest()


def validate_vector(value, dimension, normalize=True):
    # pgvector >= 0.5 renvoie un objet Vector, pas toujours un ndarray.
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (dimension,):
        raise ValueError(f"Vecteur de dimension {dimension} requis.")
    if not np.isfinite(vector).all():
        raise ValueError("Vecteur non fini.")
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Vecteur nul ou norme non finie.")
    return vector / norm if normalize else vector


def preprocess_text(text):
    """Même traitement pour requêtes et documents ; aucun préfixe ni troncature."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Texte non vide requis.")
    return text.strip()
