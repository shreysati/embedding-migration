"""Tests for the E1 strategies on small made-up data with real-looking relevance labels."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adapters import normalize  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.migration import (  # noqa: E402
    migrated_ids,
    neighbour_agreement,
    rrf_merge,
    run_stage,
    share_from_m,
    sized_merge,
)


def toy(n_docs=600, n_q=60, d_a=16, d_b=32, seed=0):
    """B is the 'good' space: query i's relevant doc is i. A is a noisy linear view of B."""
    rng = np.random.default_rng(seed)
    b_docs = normalize(rng.standard_normal((n_docs, d_b))).astype(np.float32)
    b_q = normalize(b_docs[:n_q] + 0.1 * rng.standard_normal((n_q, d_b))).astype(np.float32)
    w = rng.standard_normal((d_a, d_b)).astype(np.float32)
    a_docs = normalize(b_docs @ w.T + 0.3 * rng.standard_normal((n_docs, d_a))).astype(np.float32)
    a_q = normalize(b_q @ w.T + 0.3 * rng.standard_normal((n_q, d_a))).astype(np.float32)
    doc_ids = [f"d{i}" for i in range(n_docs)]
    q_ids = [f"q{i}" for i in range(n_q)]
    qrels = {f"q{i}": {f"d{i}": 1} for i in range(n_q)}
    return a_docs, a_q, b_docs, b_q, doc_ids, q_ids, qrels


def scores(results, qrels):
    return {key: evaluate(run, qrels)["ndcg@10"] for key, (run, _) in results.items()}


def test_migrated_set_grows_and_nests():
    order = np.random.default_rng(0).permutation(100)
    small, big = migrated_ids(order, 0.1), migrated_ids(order, 0.5)
    assert len(small) == 10 and len(big) == 50
    assert set(small) <= set(big)
    assert len(migrated_ids(order, 0.0)) == 0 and len(migrated_ids(order, 1.0)) == 100


def test_rrf_merge_ranks_by_summed_reciprocal_rank():
    merged = rrf_merge([["a", "b", "c"], ["b", "d"]], k=3)
    assert list(merged) == ["b", "a", "d"]       # b is in both lists so it wins
    assert merged["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_endpoints_match_the_simple_cases():
    a_docs, a_q, b_docs, b_q, doc_ids, q_ids, qrels = toy()
    none = run_stage(a_docs, a_q, b_docs, b_q, doc_ids, q_ids, np.array([], dtype=int))
    s0 = scores(none, qrels)
    assert set(none) == {("stale", None), ("full_rebuild", None), ("dual_rrf", None), ("dual_rrf_all_a", None),
                         ("dual_sized", None), ("dual_calibrated", None),
                         ("dual_tail", None)}
    assert s0["dual_rrf", None] == pytest.approx(s0["stale", None])        # nothing migrated yet

    every = run_stage(a_docs, a_q, b_docs, b_q, doc_ids, q_ids, np.arange(len(doc_ids)))
    s1 = scores(every, qrels)
    assert s1["mixed", "procrustes"] == pytest.approx(s1["full_rebuild", None])   # all real B vectors
    assert s1["dual_rrf", None] == pytest.approx(s1["full_rebuild", None])


def test_mixed_index_improves_as_migration_goes_on():
    a_docs, a_q, b_docs, b_q, doc_ids, q_ids, qrels = toy()
    order = np.random.default_rng(1).permutation(len(doc_ids))
    early = scores(run_stage(a_docs, a_q, b_docs, b_q, doc_ids, q_ids, migrated_ids(order, 0.2)), qrels)
    late = scores(run_stage(a_docs, a_q, b_docs, b_q, doc_ids, q_ids, migrated_ids(order, 0.8)), qrels)
    assert late["mixed", "procrustes"] > early["mixed", "procrustes"]
    assert late["full_rebuild", None] >= late["mixed", "procrustes"] - 1e-9


def test_mixed_index_never_uses_unmigrated_b_vectors():
    """If the mixed index peeked at real B vectors for unmigrated docs, wrecking those
    vectors would change its results. They must stay the same, since it shouldn't see them."""
    a_docs, a_q, b_docs, b_q, doc_ids, q_ids, qrels = toy()
    m = migrated_ids(np.random.default_rng(2).permutation(len(doc_ids)), 0.3)
    wrecked = b_docs.copy()
    u = np.setdiff1d(np.arange(len(doc_ids)), m)
    wrecked[u] = normalize(np.random.default_rng(3).standard_normal(wrecked[u].shape)).astype(np.float32)
    ok = scores(run_stage(a_docs, a_q, b_docs, b_q, doc_ids, q_ids, m), qrels)
    bad = scores(run_stage(a_docs, a_q, wrecked, b_q, doc_ids, q_ids, m), qrels)
    for key in [("mixed", "procrustes"), ("query_adapter", "procrustes"), ("dual_rrf", None)]:
        assert ok[key] == pytest.approx(bad[key])


def test_agreement_is_one_for_identical_spaces_and_lower_otherwise():
    a_docs, a_q, b_docs, b_q, *_ = toy()
    assert neighbour_agreement(b_docs, b_q, b_docs, b_q) == pytest.approx(1.0)
    assert neighbour_agreement(a_docs, a_q, b_docs, b_q) < 1.0


def test_costs_are_reported():
    a_docs, a_q, b_docs, b_q, doc_ids, q_ids, _ = toy()
    res = run_stage(a_docs, a_q, b_docs, b_q, doc_ids, q_ids, np.arange(100))
    assert res["dual_rrf", None][1]["query_encodings"] == 2
    assert res["mixed", "procrustes"][1]["index_mb"] == pytest.approx(600 * 32 * 4 / 1e6)
    assert all(info["ms_per_query"] >= 0 for _, info in res.values())


def skewed_toy(seed=0, offset=3.0):
    """Like toy(), but every B vector also leans toward one shared direction, the way
    bge-small's vectors do. A is built from B before the lean, so it doesn't have it."""
    rng = np.random.default_rng(seed)
    n_docs, n_q, d_a, d_b = 600, 60, 16, 32
    raw = rng.standard_normal((n_docs, d_b)).astype(np.float32)
    raw_q = raw[:n_q] + 0.1 * rng.standard_normal((n_q, d_b)).astype(np.float32)
    lean = normalize(rng.standard_normal((1, d_b))).astype(np.float32) * offset * np.sqrt(d_b) / 4
    b_docs = normalize(raw + lean).astype(np.float32)
    b_q = normalize(raw_q + lean).astype(np.float32)
    w = rng.standard_normal((d_a, d_b)).astype(np.float32)
    a_docs = normalize(raw @ w.T + 0.3 * rng.standard_normal((n_docs, d_a))).astype(np.float32)
    a_q = normalize(raw_q @ w.T + 0.3 * rng.standard_normal((n_q, d_a))).astype(np.float32)
    doc_ids = [f"d{i}" for i in range(n_docs)]
    q_ids = [f"q{i}" for i in range(n_q)]
    qrels = {f"q{i}": {f"d{i}": 1} for i in range(n_q)}
    return a_docs, a_q, b_docs, b_q, doc_ids, q_ids, qrels


def test_centering_removes_bias_toward_migrated_docs():
    a, aq, b, bq, ids, qids, qrels = skewed_toy()
    order = np.random.default_rng(1).permutation(len(ids))
    m = migrated_ids(order, 0.2)
    res = run_stage(a, aq, b, bq, ids, qids, m)
    plain = res["mixed", "procrustes"][1]["top10_from_m"]
    fixed = res["mixed_centered", "procrustes"][1]["top10_from_m"]
    # without the fix, migrated docs crowd the top 10; with it the share drops a lot
    assert plain > 0.8
    assert fixed < plain - 0.3
    sc = scores(res, qrels)
    assert sc["mixed_centered", "procrustes"] > sc["mixed", "procrustes"]


def test_share_from_m_counts_top10_only():
    run = {"q": {f"d{i}": 100 - i for i in range(20)}}
    assert share_from_m(run, {"d0", "d1", "d15"}) == pytest.approx(0.2)
    assert np.isnan(share_from_m({}, {"d0"}))


def test_dual_rrf_all_a_keeps_old_list_whole():
    a, aq, b, bq, ids, qids, qrels = toy()
    res = run_stage(a, aq, b, bq, ids, qids, np.array([], dtype=int))
    sc = scores(res, qrels)
    # nothing migrated: both RRF versions are just the stale search
    assert sc["dual_rrf_all_a", None] == pytest.approx(sc["stale", None])
    order = np.random.default_rng(0).permutation(len(ids))
    res = run_stage(a, aq, b, bq, ids, qids, migrated_ids(order, 0.5))
    assert res["dual_rrf_all_a", None][1]["index_mb"] > res["dual_rrf", None][1]["index_mb"]
    # migrated docs show up in both lists, so RRF adds their scores and they get pushed up
    assert res["dual_rrf_all_a", None][1]["top10_from_m"] > res["dual_rrf", None][1]["top10_from_m"]


def test_sized_merge_orders_by_estimated_overall_rank():
    # list over 10% of the corpus: its rank 1 is roughly rank 10 overall
    run = sized_merge([["u1", "u2", "u3"], ["m1"]], [0.9, 0.1], k=10)
    order = sorted(run, key=lambda d: -run[d])
    assert order == ["u1", "u2", "u3", "m1"]


@pytest.mark.parametrize("skewed", [False, True])
def test_dual_sized_ends_match_and_share_tracks_p(skewed):
    a, aq, b, bq, ids, qids, qrels = skewed_toy() if skewed else toy()
    sc0 = scores(run_stage(a, aq, b, bq, ids, qids, np.array([], dtype=int)), qrels)
    assert sc0["dual_sized", None] == pytest.approx(sc0["stale", None])
    sc1 = scores(run_stage(a, aq, b, bq, ids, qids, np.arange(len(ids))), qrels)
    assert sc1["dual_sized", None] == pytest.approx(sc1["full_rebuild", None])
    order = np.random.default_rng(2).permutation(len(ids))
    res = run_stage(a, aq, b, bq, ids, qids, migrated_ids(order, 0.3))
    assert abs(res["dual_sized", None][1]["top10_from_m"] - 0.3) < 0.1


def test_calibration_beats_plain_mixed_on_skewed_model():
    a, aq, b, bq, ids, qids, qrels = skewed_toy()
    order = np.random.default_rng(1).permutation(len(ids))
    res = run_stage(a, aq, b, bq, ids, qids, migrated_ids(order, 0.2))
    plain = res["mixed", "procrustes"][1]["top10_from_m"]
    cal = res["mixed_calibrated", "procrustes"][1]["top10_from_m"]
    assert cal < plain - 0.3
    sc = scores(res, qrels)
    assert sc["mixed_calibrated", "procrustes"] > sc["mixed", "procrustes"]


def test_dual_calibrated_ends_match():
    a, aq, b, bq, ids, qids, qrels = skewed_toy()
    sc0 = scores(run_stage(a, aq, b, bq, ids, qids, np.array([], dtype=int)), qrels)
    assert sc0["dual_calibrated", None] == pytest.approx(sc0["stale", None])
    sc1 = scores(run_stage(a, aq, b, bq, ids, qids, np.arange(len(ids))), qrels)
    assert sc1["dual_calibrated", None] == pytest.approx(sc1["full_rebuild", None])


def test_dual_calibrated_has_no_bias_toward_either_list():
    # the skewed B model gives every real B doc a high score; calibration should cancel it
    a, aq, b, bq, ids, qids, qrels = skewed_toy()
    order = np.random.default_rng(1).permutation(len(ids))
    for p in (0.2, 0.5):
        res = run_stage(a, aq, b, bq, ids, qids, migrated_ids(order, p))
        assert abs(res["dual_calibrated", None][1]["top10_from_m"] - p) < 0.15
        assert res["dual_rrf", None][1]["top10_from_m"] > res["dual_calibrated", None][1]["top10_from_m"] or p == 0.5


@pytest.mark.parametrize("skewed", [False, True])
def test_dual_tail_ends_match_and_share_tracks_p(skewed):
    a, aq, b, bq, ids, qids, qrels = skewed_toy() if skewed else toy()
    sc0 = scores(run_stage(a, aq, b, bq, ids, qids, np.array([], dtype=int)), qrels)
    assert sc0["dual_tail", None] == pytest.approx(sc0["stale", None])
    sc1 = scores(run_stage(a, aq, b, bq, ids, qids, np.arange(len(ids))), qrels)
    assert sc1["dual_tail", None] == pytest.approx(sc1["full_rebuild", None])
    order = np.random.default_rng(2).permutation(len(ids))
    for p in (0.2, 0.5):
        res = run_stage(a, aq, b, bq, ids, qids, migrated_ids(order, p))
        assert abs(res["dual_tail", None][1]["top10_from_m"] - p) < 0.15
