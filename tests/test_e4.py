"""Tests for E4: the new calibration strategies and the clusters order."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_e1 import skewed_toy, toy  # noqa: E402

from src.adapters import normalize  # noqa: E402
from src.calibration import E4_STRATEGIES, reference_rows, run_stage_e4  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.migration import migrated_ids, run_stage  # noqa: E402
from src.orders import cluster_order  # noqa: E402

NEW = ("dual_refz", "dual_tail_ref", "dual_tail_unpaired")


def scores(results, qrels):
    return {name: evaluate(run, qrels)["ndcg@10"] for name, (run, _) in results.items()}


def test_reference_set_size_follows_the_weaviate_post():
    assert len(reference_rows(600)) == 60            # 10% of a small corpus
    assert len(reference_rows(57638)) == 5000        # 5,000 docs once the corpus is big
    r = reference_rows(600, seed=1)
    assert len(np.unique(r)) == len(r) and (np.diff(r) > 0).all()


@pytest.mark.parametrize("skewed", [False, True])
def test_ends_match_stale_and_full_rebuild(skewed):
    a, aq, b, bq, ids, qids, qrels = skewed_toy() if skewed else toy()
    ref = reference_rows(len(ids))
    sc0 = scores(run_stage_e4(a, aq, b, bq, ids, qids, np.array([], dtype=int), ref), qrels)
    sc1 = scores(run_stage_e4(a, aq, b, bq, ids, qids, np.arange(len(ids)), ref), qrels)
    for name in E4_STRATEGIES:
        if name != "full_rebuild":   # nothing migrated: everything is the old index
            assert sc0[name] == pytest.approx(sc0["stale"]), name
        if name != "stale":          # everything migrated: everything is the new index
            assert sc1[name] == pytest.approx(sc1["full_rebuild"]), name


def test_shared_strategies_match_e1_exactly():
    # same code as E1, so E4's random-order rows can be checked against E1 and E3
    a, aq, b, bq, ids, qids, _ = skewed_toy()
    m = migrated_ids(np.random.default_rng(1).permutation(len(ids)), 0.3)
    e1 = run_stage(a, aq, b, bq, ids, qids, m)
    e4 = run_stage_e4(a, aq, b, bq, ids, qids, m, reference_rows(len(ids)))
    for name in ("stale", "full_rebuild", "dual_rrf", "dual_calibrated", "dual_tail"):
        key = (name, None)
        assert e4[name][0] == e1[key][0], name
        assert e4[name][1]["top10_from_m"] == pytest.approx(e1[key][1]["top10_from_m"])


def test_new_strategies_only_use_vectors_they_would_have():
    """B vectors exist only for M and the reference set R. And in an in-place migration the
    old vectors of migrated docs are gone, except R's, which are kept on purpose. Wreck
    everything a strategy shouldn't have and its output must not move."""
    a, aq, b, bq, ids, qids, _ = skewed_toy()
    n = len(ids)
    m = migrated_ids(np.random.default_rng(2).permutation(n), 0.3)
    ref = reference_rows(n)
    rng = np.random.default_rng(3)
    b_bad, a_bad = b.copy(), a.copy()
    no_b = np.setdiff1d(np.arange(n), np.union1d(m, ref))
    b_bad[no_b] = normalize(rng.standard_normal(b_bad[no_b].shape)).astype(np.float32)
    gone_a = np.setdiff1d(m, ref)
    a_bad[gone_a] = normalize(rng.standard_normal(a_bad[gone_a].shape)).astype(np.float32)
    ok = run_stage_e4(a, aq, b, bq, ids, qids, m, ref)
    bad = run_stage_e4(a_bad, aq, b_bad, bq, ids, qids, m, ref)
    for name in NEW:
        assert ok[name][0] == bad[name][0], f"{name} used a vector it wouldn't have"


@pytest.mark.parametrize("p", [0.2, 0.5])
def test_new_strategies_keep_the_share_near_p_under_random_order(p):
    a, aq, b, bq, ids, qids, _ = skewed_toy()
    m = migrated_ids(np.random.default_rng(2).permutation(len(ids)), p)
    res = run_stage_e4(a, aq, b, bq, ids, qids, m, reference_rows(len(ids)))
    for name in NEW:
        assert abs(res[name][1]["top10_from_m"] - p) < 0.15, name
    # the uncalibrated merge is the one that drifts on the skewed model
    assert res["dual_rrf"][1]["top10_from_m"] > res["dual_tail"][1]["top10_from_m"] or p == 0.5


def test_cluster_order_migrates_whole_clusters():
    a, *_ = toy()
    order = cluster_order(a, seed=0)
    assert sorted(order) == list(range(len(a)))
    assert (cluster_order(a, seed=0) == order).all()          # same seed, same order
    assert not (cluster_order(a, seed=1) == order).all()
    # each cluster should sit in one unbroken stretch of the order
    import faiss
    km = faiss.Kmeans(a.shape[1], 10, niter=20, seed=0, spherical=True, verbose=False)
    km.train(np.ascontiguousarray(a))
    _, labels = km.index.search(np.ascontiguousarray(a), 1)
    seq = labels[order, 0]
    assert (np.diff(seq) != 0).sum() == len(np.unique(seq)) - 1
