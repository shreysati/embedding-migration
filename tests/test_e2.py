"""Tests for the HNSW version of the migration strategies."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from test_e1 import skewed_toy  # noqa: E402

from src.hnsw_migration import (  # noqa: E402
    MISSING,
    GrowingIndex,
    build_hnsw,
    flat_search,
    run_stage_hnsw,
    search,
    split_overlap,
    tail_line,
    top10_overlap,
)
from src.metrics import evaluate  # noqa: E402
from src.migration import dual_tail, migrated_ids, mixed_vectors  # noqa: E402


def test_filtered_search_only_returns_allowed_rows():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 16)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    index = build_hnsw(x)
    allowed = np.sort(rng.choice(500, 100, replace=False))
    _, idx = search(index, x[:20], 10, 64, allowed=allowed, n=500)
    found = idx[idx >= 0]
    assert len(found) > 0 and np.isin(found, allowed).all()


def test_growing_index_maps_back_to_rows():
    rng = np.random.default_rng(1)
    b = rng.standard_normal((300, 8)).astype(np.float32)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    order = rng.permutation(300)
    g = GrowingIndex(8)
    g.add(b, order[:50])
    g.add(b, order[50:120])
    # each migrated doc's own vector should find itself
    _, idx = g.search(b[order[:120]], 1, 64)
    assert (idx[:, 0] == order[:120]).mean() > 0.95


def test_tail_line_ignores_missing_ranks():
    x = np.array([[0.9, 0.8, 0.7, 0.6, MISSING * 2]])
    y = 2 * x + 1
    y[0, 4] = MISSING * 2
    slope, icept = tail_line(x, y)
    assert slope[0, 0] == pytest.approx(2) and icept[0, 0] == pytest.approx(1)
    # too few ranks: identity
    s, c = tail_line(np.array([[0.5, MISSING * 2, MISSING * 2]]), np.array([[0.4, 0.3, MISSING * 2]]))
    assert s[0, 0] == 1 and c[0, 0] == 0


def test_hnsw_strategies_match_exact_with_high_ef():
    a, aq, b, bq, ids, qids, qrels = skewed_toy()
    order = np.random.default_rng(3).permutation(len(ids))
    m = migrated_ids(order, 0.4)
    u = np.setdiff1d(np.arange(len(ids)), m)
    a_index, b_full = build_hnsw(a), build_hnsw(b)
    g = GrowingIndex(b.shape[1])
    g.add(b, order[:len(m)])
    mixed = build_hnsw(mixed_vectors(a, b, m, u)[2])
    res = run_stage_hnsw(a_index, b_full, g, mixed, aq, bq, ids, qids, m, u, k=100, ef=400)
    assert set(res) == {"stale", "full_rebuild", "mixed_calibrated", "dual_tail", "dual_rrf"}
    res = run_stage_hnsw(a_index, b_full, g, mixed, aq, bq, ids, qids, m, u, k=100, ef=400, a_docs=a, b_docs=b)
    assert "dual_tail_hybrid" in res
    exact = dual_tail(a, aq, b, bq, ids, qids, m, u, 100)
    assert top10_overlap(res["dual_tail"][0], exact) > 0.95
    assert evaluate(res["dual_tail"][0], qrels)["ndcg@10"] == pytest.approx(evaluate(exact, qrels)["ndcg@10"], abs=0.03)


def test_overlap_of_identical_runs_is_one():
    run = {"q": {f"d{i}": 10 - i for i in range(10)}}
    assert top10_overlap(run, run) == 1.0


def test_flat_search_matches_exact_and_pads():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((200, 8)).astype(np.float32)
    q = rng.standard_normal((5, 8)).astype(np.float32)
    rows = np.sort(rng.choice(200, 30, replace=False))
    s, i = flat_search(x, q, 50, rows)
    assert s.shape == (5, 50) and (i[:, 30:] == -1).all()
    best = rows[np.argmax(q @ x[rows].T, axis=1)]
    assert (i[:, 0] == best).all()


def test_hybrid_fixes_selective_filter():
    a, aq, b, bq, ids, qids, qrels = skewed_toy()
    order = np.random.default_rng(5).permutation(len(ids))
    m = migrated_ids(order, 0.05)
    u = np.setdiff1d(np.arange(len(ids)), m)
    a_index = build_hnsw(a, M=4, ef_construction=16)   # a weak graph, so filtering struggles
    g = GrowingIndex(b.shape[1])
    g.add(b, order[:len(m)])
    res = run_stage_hnsw(a_index, build_hnsw(b), g, None, aq, bq, ids, qids, m, u, k=100, ef=16, a_docs=a, b_docs=b)
    assert res["dual_tail_hybrid"][1]["short"] == 0.0
    exact = dual_tail(a, aq, b, bq, ids, qids, m, u, 100)
    assert top10_overlap(res["dual_tail_hybrid"][0], exact) >= top10_overlap(res["dual_tail"][0], exact)


def test_split_overlap_counts_each_group():
    exact = {"q": {"m1": 3, "u1": 2, "u2": 1}}
    run = {"q": {"m1": 3, "u1": 2, "x": 1}}
    native, translated = split_overlap(run, exact, {"m1"}, k=3)
    assert native == 1.0 and translated == 0.5
