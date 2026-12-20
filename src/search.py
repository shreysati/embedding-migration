"""Exact and HNSW search using FAISS.

Vectors are normalized, so inner product is the same as cosine similarity.
"""

import time

import faiss
import numpy as np


def exact_search(doc_vecs, query_vecs, k=100):
    """Brute-force top-k. Used as the ground truth for HNSW."""
    index = faiss.IndexFlatIP(doc_vecs.shape[1])
    index.add(doc_vecs)
    scores, idx = index.search(query_vecs, k)
    return scores, idx


def build_hnsw(doc_vecs, M=32, ef_construction=200):
    """Build an HNSW index. M is links per node, ef_construction is how hard it tries while building."""
    index = faiss.IndexHNSWFlat(doc_vecs.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(doc_vecs)
    return index


def hnsw_search(index, query_vecs, k=100, ef_search=64):
    """Search HNSW. Higher ef_search is slower but more accurate. Also returns ms per query."""
    index.hnsw.efSearch = max(ef_search, k)  # no point going below k
    start = time.perf_counter()
    scores, idx = index.search(query_vecs, k)
    ms_per_query = 1000 * (time.perf_counter() - start) / len(query_vecs)
    return scores, idx, ms_per_query


def to_run(scores, idx, doc_ids, query_ids):
    """Convert FAISS output to {query_id: {doc_id: score}}, which is what pytrec_eval takes."""
    run = {}
    for qi, qid in enumerate(query_ids):
        run[qid] = {
            doc_ids[j]: float(s)
            for j, s in zip(idx[qi], scores[qi])
            if j != -1  # faiss fills with -1 if there are fewer than k docs
        }
    return run


def ann_recall(approx_idx, exact_idx, k=10):
    """How many of the true top-k the approximate search found, averaged over queries."""
    hits = [
        len(set(a[:k]) & set(e[:k])) / k
        for a, e in zip(approx_idx, exact_idx)
    ]
    return float(np.mean(hits))
