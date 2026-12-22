"""No strategy may look at new-model (B) vectors of docs that haven't been re-embedded yet.

The check: replace the B vectors of every unmigrated doc with random noise and run the
stage again. Only full_rebuild is allowed to change, since it's the one strategy that
assumes everything is re-embedded. Everything else has to give exactly the same ranked
lists, docs and scores, not just the same nDCG (a leak can leave nDCG unchanged by luck).

test_e1 already does this for three strategies. This covers all of them, at a small,
middle and large migrated share, on both toy setups, and for the HNSW version too.
"""

import sys
from pathlib import Path

import faiss
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_e1 import skewed_toy, toy  # noqa: E402

from src.adapters import normalize  # noqa: E402
from src.hnsw_migration import GrowingIndex, build_hnsw, run_stage_hnsw  # noqa: E402
from src.migration import migrated_ids, mixed_vectors, run_stage  # noqa: E402


def wreck_unmigrated(b_docs, m, seed=3):
    """Copy of b_docs where every doc outside m gets a random unit vector instead."""
    u = np.setdiff1d(np.arange(len(b_docs)), m)
    wrecked = b_docs.copy()
    wrecked[u] = normalize(np.random.default_rng(seed).standard_normal(wrecked[u].shape)).astype(np.float32)
    return wrecked, u


@pytest.mark.parametrize("maker", [toy, skewed_toy], ids=["toy", "skewed"])
@pytest.mark.parametrize("p", [0.05, 0.3, 0.8])
def test_exact_strategies_ignore_unmigrated_b_vectors(maker, p):
    a, aq, b, bq, ids, qids, _ = maker()
    m = migrated_ids(np.random.default_rng(2).permutation(len(ids)), p)
    wrecked, _ = wreck_unmigrated(b, m)
    ok = run_stage(a, aq, b, bq, ids, qids, m)
    bad = run_stage(a, aq, wrecked, bq, ids, qids, m)
    assert set(ok) == set(bad)
    # full_rebuild does use those vectors, so wrecking them has to show up there.
    # If it didn't, this test wouldn't be checking anything.
    assert ok["full_rebuild", None][0] != bad["full_rebuild", None][0]
    for key in ok:
        if key != ("full_rebuild", None):
            assert ok[key][0] == bad[key][0], f"{key} changed when unmigrated B vectors were wrecked"


def test_trained_adapters_ignore_unmigrated_b_vectors():
    # lowrank and mlp go through a different training path from procrustes, so check them
    # once too. Training is seeded, so the two runs should match exactly.
    a, aq, b, bq, ids, qids, _ = skewed_toy()
    m = migrated_ids(np.random.default_rng(2).permutation(len(ids)), 0.3)
    wrecked, _ = wreck_unmigrated(b, m)
    kinds = ("lowrank", "mlp")
    ok = run_stage(a, aq, b, bq, ids, qids, m, adapters=kinds)
    bad = run_stage(a, aq, wrecked, bq, ids, qids, m, adapters=kinds)
    for key in ok:
        if key[1] in kinds:
            assert ok[key][0] == bad[key][0], f"{key} changed when unmigrated B vectors were wrecked"


def hnsw_stage(a, aq, b, bq, ids, qids, order, m, u, a_index):
    """Build the B-side indexes the way scripts/08_run_e2.py does, then run every strategy."""
    b_full = build_hnsw(b)
    g = GrowingIndex(b.shape[1])
    g.add(b, order[:len(m)])
    mixed = build_hnsw(mixed_vectors(a, b, m, u)[2])
    return run_stage_hnsw(a_index, b_full, g, mixed, aq, bq, ids, qids, m, u, k=100, ef=64, a_docs=a, b_docs=b)


@pytest.mark.parametrize("p", [0.05, 0.4])
def test_hnsw_strategies_ignore_unmigrated_b_vectors(p):
    # one thread, so building the same index twice gives the same graph
    threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        a, aq, b, bq, ids, qids, _ = skewed_toy()
        order = np.random.default_rng(4).permutation(len(ids))
        m = migrated_ids(order, p)
        wrecked, u = wreck_unmigrated(b, m)
        a_index = build_hnsw(a)   # A vectors aren't touched, so both runs can share it
        ok = hnsw_stage(a, aq, b, bq, ids, qids, order, m, u, a_index)
        bad = hnsw_stage(a, aq, wrecked, bq, ids, qids, order, m, u, a_index)
    finally:
        faiss.omp_set_num_threads(threads)
    assert set(ok) == set(bad) and "dual_tail_hybrid" in ok
    assert ok["full_rebuild"][0] != bad["full_rebuild"][0]
    for name in ok:
        if name != "full_rebuild":
            assert ok[name][0] == bad[name][0], f"{name} changed when unmigrated B vectors were wrecked"
