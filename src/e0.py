"""E0: the Drift-Adapter reproduction, minus the loading and embedding.

Kept separate from the script so the tests can run it on random vectors.

What gets measured (following the paper):
- ground truth = exact top-10 neighbours using the NEW model for queries and docs
- the index is HNSW (M=32, efConstruction=200, efSearch=50) built on the OLD vectors
- an adapter maps each new-model query into the old space, then we search the old index
- ARR = recall@10 with the adapter / recall@10 of the new model searching its own HNSW index

Our additions:
- a "stale" row: old model queries on the old index, i.e. not upgrading at all. An adapter that
  copied the old model's queries perfectly would score exactly this. One that keeps something
  the new query knows can do better (in E1 that happens for ada-002 to 3-large)
- MRR as 1/rank of the true nearest neighbour within the top 10. The paper reports MRR but
  doesn't say how it's computed, so treat that column as our version of it.
- cos_to_old_query: how close each mapped query is to the old model's own encoding of it,
  i.e. how good the translation is, separate from how well it searches.
- recall@10_old_truth: recall against the OLD model's exact neighbours instead. If a paper
  had scored against those by mistake, adapters would look much better, so we report both.
"""

import time

import numpy as np

from .adapters import make_adapter, per_query_latency_us
from .search import build_hnsw, exact_search, hnsw_search

PAPER_AGNEWS = {  # Table 1, MiniLM -> MPNet, mean of 5 runs
    "procrustes": {"r10_arr": 0.974, "mrr_arr": 0.965, "latency_us": 3.1},
    "lowrank": {"r10_arr": 0.983, "mrr_arr": 0.975, "latency_us": 4.7},
    "mlp": {"r10_arr": 0.992, "mrr_arr": 0.988, "latency_us": 8.0},
}


def recall_at_k(found, truth, k=10):
    return float(np.mean([len(set(f[:k]) & set(t[:k])) / k for f, t in zip(found, truth)]))


def mrr_of_top1(found, truth, k=10):
    """1/rank of the true nearest neighbour in the returned top k (0 if it's missing)."""
    scores = []
    for f, t in zip(found, truth):
        hits = np.where(f[:k] == t[0])[0]
        scores.append(1.0 / (hits[0] + 1) if len(hits) else 0.0)
    return float(np.mean(scores))


def run_e0(old_db, old_q, new_db, new_q, adapters=("procrustes", "lowrank", "mlp"),
           n_pairs=20000, seeds=(0, 1, 2, 3, 4), ef_search=50, device="cpu", log=print):
    """Runs the whole comparison and returns a list of result rows (one per adapter per seed)."""
    k = 10
    log("ground truth: exact search with the new model")
    _, truth = exact_search(new_db, new_q, k=k)
    _, old_truth = exact_search(old_db, old_q, k=k)  # the old model's own exact neighbours

    log("new model on its own HNSW index (the ARR denominator)")
    new_index = build_hnsw(new_db)
    _, new_found, new_ms = hnsw_search(new_index, new_q, k=k, ef_search=ef_search)
    base_recall = recall_at_k(new_found, truth, k)
    base_mrr = mrr_of_top1(new_found, truth, k)

    log("old model's HNSW index (what the adapters search)")
    old_index = build_hnsw(old_db)
    _, stale_found, _ = hnsw_search(old_index, old_q, k=k, ef_search=ef_search)

    rows = [
        {"method": "new_model_direct", "seed": None, "recall@10": base_recall, "mrr": base_mrr,
         "r10_arr": 1.0, "mrr_arr": 1.0, "latency_us": 0.0, "hnsw_ms_per_query": new_ms},
        {"method": "stale_old_model", "seed": None,
         "recall@10": recall_at_k(stale_found, truth, k), "mrr": mrr_of_top1(stale_found, truth, k),
         "r10_arr": recall_at_k(stale_found, truth, k) / base_recall,
         "mrr_arr": mrr_of_top1(stale_found, truth, k) / base_mrr, "latency_us": 0.0,
         "cos_to_old_query": 1.0, "recall@10_old_truth": recall_at_k(stale_found, old_truth, k)},
    ]

    n_pairs = min(n_pairs, len(new_db))
    for seed in seeds:
        rng = np.random.default_rng(seed)
        pairs = rng.choice(len(new_db), n_pairs, replace=False)  # pairs come from the database
        for kind in adapters:
            adapter = make_adapter(kind, device=device)
            if kind == "procrustes":
                adapter.fit(new_db[pairs], old_db[pairs])
            else:
                adapter.fit(new_db[pairs], old_db[pairs], seed=seed)
            t0 = time.perf_counter()
            mapped = adapter.transform(new_q)
            batch_us = 1e6 * (time.perf_counter() - t0) / len(new_q)
            _, found, _ = hnsw_search(old_index, mapped, k=k, ef_search=ef_search)
            rec, mrr = recall_at_k(found, truth, k), mrr_of_top1(found, truth, k)
            row = {
                "method": kind, "seed": seed, "recall@10": rec, "mrr": mrr,
                "r10_arr": rec / base_recall, "mrr_arr": mrr / base_mrr,
                # one query at a time from Python (includes call overhead), and all queries in one batch
                "latency_us": per_query_latency_us(adapter, new_q),
                "batch_latency_us": batch_us,
                "cos_to_old_query": float(np.mean(np.sum(mapped * old_q, axis=1))),
                "recall@10_old_truth": recall_at_k(found, old_truth, k),
                "epochs": getattr(adapter, "epochs_run", None),
            }
            rows.append(row)
            log(f"  seed {seed}  {kind:10s}  R@10 ARR {row['r10_arr']:.3f}  MRR ARR {row['mrr_arr']:.3f}  "
                f"cos to old query {row['cos_to_old_query']:.3f}  R@10 vs old truth {row['recall@10_old_truth']:.3f}")
    return rows
