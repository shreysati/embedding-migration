"""Turn text into vectors, and save them so each model runs over each dataset only once.

Saved files, per dataset and model:
  cache/<dataset>/<model>/docs.npy        float32, one row per document
  cache/<dataset>/<model>/docs_ids.json   the document id of each row
  cache/<dataset>/<model>/queries.npy, queries_ids.json   the same for test queries
  cache/<dataset>/<model>/info.json       which model and settings made them
"""

import json
import time
from pathlib import Path

import numpy as np

from .config import CACHE_DIR, MODELS


def pick_device():
    """Use a GPU if there is one (CUDA or Apple's MPS), otherwise the CPU."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_key, device=None):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODELS[model_key]["name"], device=device or pick_device())


def encode(model, texts, prefix="", batch_size=64):
    """Encode texts as unit-length float32 vectors, so inner product = cosine."""
    texts = [prefix + t for t in texts]
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return np.asarray(vecs, dtype=np.float32)


def _paths(dataset_name, model_key, kind, cache_dir):
    folder = Path(cache_dir) / dataset_name / model_key
    return folder, folder / f"{kind}.npy", folder / f"{kind}_ids.json"


def get_embeddings(dataset, model_key, kind, model=None, cache_dir=CACHE_DIR, batch_size=64):
    """Return (vectors, ids) for the documents (kind="docs") or test queries (kind="queries").

    Loads from the cache when it exists. Otherwise encodes with `model`
    (loaded here if not given) and saves the result.
    """
    if kind == "docs":
        ids, texts, prefix = dataset.doc_ids, dataset.doc_texts, ""
    elif kind == "queries":
        ids, texts, prefix = dataset.query_ids, dataset.query_texts, MODELS[model_key]["query_prefix"]
    else:
        raise ValueError("kind must be 'docs' or 'queries'")

    folder, vec_path, ids_path = _paths(dataset.name, model_key, kind, cache_dir)

    if vec_path.exists() and ids_path.exists():
        cached_ids = json.loads(ids_path.read_text())
        if cached_ids != list(ids):
            raise RuntimeError(
                f"Cached ids in {ids_path} don't match the dataset. "
                "Delete that folder and re-run to rebuild it."
            )
        return np.load(vec_path), cached_ids

    if model is None:
        model = load_model(model_key)
    start = time.time()
    vecs = encode(model, texts, prefix=prefix, batch_size=batch_size)
    seconds = time.time() - start

    expected_dim = MODELS[model_key]["dim"]
    if vecs.shape != (len(ids), expected_dim):
        raise RuntimeError(f"Expected shape {(len(ids), expected_dim)}, got {vecs.shape}")

    folder.mkdir(parents=True, exist_ok=True)
    np.save(vec_path, vecs)
    ids_path.write_text(json.dumps(list(ids)))

    # Keep a record of what made these vectors, for the report's reproducibility notes.
    info_path = folder / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info.update({
        "model": MODELS[model_key]["name"],
        "max_seq_length": getattr(model, "max_seq_length", None),
        f"{kind}_count": len(ids),
        f"{kind}_seconds": round(seconds, 1),
        f"{kind}_query_prefix": prefix if kind == "queries" else None,
    })
    info_path.write_text(json.dumps(info, indent=2))
    return vecs, list(ids)
