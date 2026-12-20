"""Exact and HNSW search with FAISS, plus helpers to compare them.

All vectors are unit length, so inner product (METRIC_INNER_PRODUCT) is cosine similarity.
"""

import time

import faiss
import numpy as np


def exact_search(doc_vecs, query_vecs, k=100):
    """Brute-force top-k. This is the ground truth an ANN index is judged against."""
    index = faiss.IndexFlatIP(doc_vecs.shape[1])
    index.add(doc_vecs)
    scores, idx = index.search(query_vecs, k)
    return scores, idx


def build_hnsw(doc_vecs, M=32, ef_construction=200):
    """HNSW graph over the documents. M = links per node, ef_construction = build effort."""
    index = faiss.IndexHNSWFlat(doc_vecs.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(doc_vecs)
    return index


def hnsw_search(index, query_vecs, k=100, ef_search=64):
    """Search an HNSW index. A larger ef_search = more accurate and slower. Returns ms per query too."""
    index.hnsw.efSearch = max(ef_search, k)  # ef_search can't usefully be below k
    start = time.perf_counter()
    scores, idx = index.search(query_vecs, k)
    ms_per_query = 1000 * (time.perf_counter() - start) / len(query_vecs)
    return scores, idx, ms_per_query


def to_run(scores, idx, doc_ids, query_ids):
    """Turn FAISS output into the {query_id: {doc_id: score}} dict that pytrec_eval wants."""
    run = {}
    for qi, qid in enumerate(query_ids):
        run[qid] = {
            doc_ids[j]: float(s)
            for j, s in zip(idx[qi], scores[qi])
            if j != -1  # FAISS pads with -1 when it finds fewer than k
        }
    return run


def ann_recall(approx_idx, exact_idx, k=10):
    """Share of the true top-k neighbours that the ANN search also returned, averaged over queries."""
    hits = [
        len(set(a[:k]) & set(e[:k])) / k
        for a, e in zip(approx_idx, exact_idx)
    ]
    return float(np.mean(hits))
