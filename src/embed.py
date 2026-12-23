"""Encoding text with the models and caching the vectors on disk.

For each dataset/model pair, cache/<dataset>/<model>/ ends up with:
    docs.npy, docs_ids.json         doc vectors (float32) and the id of each row
    queries.npy, queries_ids.json   same thing for the test queries
    log.npy, log_ids.json           same thing for the train/dev queries (only the old model needs these)
    info.json                       model name, settings, how long it took

While a run is going, every 5,000 texts get saved to docs_parts/ (or queries_parts/).
If it crashes, running it again carries on from there.
"""

import json
import shutil
import time
from pathlib import Path

import numpy as np

from .config import CACHE_DIR, MODELS

CHUNK_SIZE = 5000  # a crash loses at most this many texts of work


def pick_device():
    """GPU if there is one (CUDA, or MPS on a Mac), otherwise CPU."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_key, device=None, attn=None):
    """Load one of the models from config.

    attn can be "eager" to skip PyTorch's fused attention kernels. Slower, but
    useful if those kernels crash on your GPU. None means the default (sdpa).
    """
    if MODELS[model_key].get("api"):
        raise SystemExit(f"{model_key} is an API model. Embed it with scripts/09_embed_api.py.")
    from sentence_transformers import SentenceTransformer
    model_kwargs = {"attn_implementation": attn} if attn else {}
    model = SentenceTransformer(MODELS[model_key]["name"], device=device or pick_device(), model_kwargs=model_kwargs)
    model.attn_used = attn or "sdpa"
    return model


def encode(model, texts, prefix="", batch_size=64):
    """Encode texts into normalized float32 vectors (so dot product = cosine)."""
    texts = [prefix + t for t in texts]
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    vecs = np.asarray(vecs, dtype=np.float32)
    check_vectors(vecs, "freshly encoded vectors")
    return vecs


def check_vectors(vecs, where):
    """Raise if there are NaNs/infs or the vectors aren't length 1.

    A flaky GPU can hand back junk without crashing, so we check everything
    we encode and everything we load from disk.
    """
    if not np.isfinite(vecs).all():
        raise RuntimeError(f"{where}: found NaN or infinite values. Re-encode (try --device cpu).")
    norms = np.linalg.norm(vecs, axis=1)
    if len(norms) and np.abs(norms - 1).max() > 1e-3:
        raise RuntimeError(f"{where}: some vectors are not unit length. Re-encode (try --device cpu).")


def _paths(dataset_name, model_key, kind, cache_dir):
    folder = Path(cache_dir) / dataset_name / model_key
    return folder, folder / f"{kind}.npy", folder / f"{kind}_ids.json"


def is_cached(dataset_name, model_key, kind, cache_dir=CACHE_DIR):
    """True if the full vectors for this dataset/model/kind are already saved."""
    _, vec_path, ids_path = _paths(dataset_name, model_key, kind, cache_dir)
    return vec_path.exists() and ids_path.exists()


def _encode_in_chunks(model, texts, ids, prefix, batch_size, parts_dir, chunk_size=CHUNK_SIZE):
    """Encode in chunks and save each one as soon as it's done.

    After a crash or Ctrl+C, the next run loads the chunks already saved
    and starts at the first missing one.
    """
    # remember what job these chunks belong to, so leftovers from a different run get thrown out
    job = {"n": len(ids), "chunk_size": chunk_size, "first_id": ids[0] if ids else None,
           "last_id": ids[-1] if ids else None, "prefix": prefix}
    job_path = parts_dir / "job.json"
    if parts_dir.exists() and (not job_path.exists() or json.loads(job_path.read_text()) != job):
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    job_path.write_text(json.dumps(job))

    starts = list(range(0, len(texts), chunk_size))
    done = sum((parts_dir / f"{i:05d}.npy").exists() for i in range(len(starts)))
    if 0 < done < len(starts):
        print(f"  resuming: {done} of {len(starts)} chunks already saved")

    pieces = []
    for i, lo in enumerate(starts):
        part = parts_dir / f"{i:05d}.npy"
        if part.exists():
            saved = np.load(part)
            check_vectors(saved, str(part))
            pieces.append(saved)
            continue
        if len(starts) > 1:
            print(f"  chunk {i + 1}/{len(starts)}")
        vecs = encode(model, texts[lo:lo + chunk_size], prefix=prefix, batch_size=batch_size)
        np.save(part, vecs)
        pieces.append(vecs)
    return np.concatenate(pieces) if pieces else np.zeros((0, 0), dtype=np.float32)


def get_embeddings(dataset, model_key, kind, model=None, cache_dir=CACHE_DIR, batch_size=64):
    """Get (vectors, ids) for a dataset's docs, test queries or logged queries.

    kind is "docs", "queries" or "log". Uses the cache if it's there, otherwise
    encodes with `model` (loads it if you don't pass one) and saves.
    """
    if kind == "docs":
        ids, texts, prefix = dataset.doc_ids, dataset.doc_texts, ""
    elif kind == "queries":
        ids, texts, prefix = dataset.query_ids, dataset.query_texts, MODELS[model_key]["query_prefix"]
    elif kind == "log":
        ids, texts, prefix = dataset.log_ids, dataset.log_texts, MODELS[model_key]["query_prefix"]
    else:
        raise ValueError("kind must be 'docs', 'queries' or 'log'")

    folder, vec_path, ids_path = _paths(dataset.name, model_key, kind, cache_dir)

    if vec_path.exists() and ids_path.exists():
        cached_ids = json.loads(ids_path.read_text())
        if cached_ids != list(ids):
            raise RuntimeError(
                f"Cached ids in {ids_path} don't match the dataset. "
                "Delete that folder and re-run to rebuild it."
            )
        vecs = np.load(vec_path)
        check_vectors(vecs, str(vec_path))
        return vecs, cached_ids

    if model is None:
        model = load_model(model_key)
    start = time.time()
    vecs = _encode_in_chunks(model, texts, ids, prefix, batch_size, folder / f"{kind}_parts")
    seconds = time.time() - start

    expected_dim = MODELS[model_key]["dim"]
    if vecs.shape != (len(ids), expected_dim):
        raise RuntimeError(f"Expected shape {(len(ids), expected_dim)}, got {vecs.shape}")

    folder.mkdir(parents=True, exist_ok=True)
    np.save(vec_path, vecs)
    ids_path.write_text(json.dumps(list(ids)))
    shutil.rmtree(folder / f"{kind}_parts", ignore_errors=True)  # full file saved, chunks not needed

    # write down how these were made, handy for the methods section
    info_path = folder / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info.update({
        "model": MODELS[model_key]["name"],
        "max_seq_length": getattr(model, "max_seq_length", None),
        "attention": getattr(model, "attn_used", None),
        "api_tokens": getattr(model, "tokens_used", None),
        "api_truncated_texts": getattr(model, "truncated", None),
        f"{kind}_count": len(ids),
        f"{kind}_made": time.strftime("%Y-%m-%d"),
        f"{kind}_seconds": round(seconds, 1),
        f"{kind}_query_prefix": prefix if kind != "docs" else None,
    })
    info_path.write_text(json.dumps(info, indent=2))
    return vecs, list(ids)
