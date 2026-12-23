"""Tests for E5: the shared-list strategies, fusing both models' scores, and the demand order."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_e1 import skewed_toy, toy  # noqa: E402

from src.adapters import normalize  # noqa: E402
from src.calibration import dual_tail_unpaired  # noqa: E402
from src.fusion import (  # noqa: E402
    MISSING,
    Lists,
    expected_line,
    fuse_migrated,
    fused,
    pair_scores,
    rrf,
    search_lists,
    tail,
    unpaired,
)
from src.metrics import evaluate  # noqa: E402
from src.migration import dual_tail, migrated_ids, rrf_merge, search, to_run  # noqa: E402
from src.orders import demand_order  # noqa: E402


def scorers(a, aq, b, bq):
    return (lambda r: pair_scores(a, aq, r)), (lambda r: pair_scores(b, bq, r))


def setup(maker, p, seed=2):
    a, aq, b, bq, ids, qids, qrels = maker()
    m = migrated_ids(np.random.default_rng(seed).permutation(len(ids)), p)
    u = np.setdiff1d(np.arange(len(ids)), m)
    return a, aq, b, bq, ids, qids, qrels, m, u, search_lists(a, aq, b, bq, m, u)


@pytest.mark.parametrize("maker", [toy, skewed_toy], ids=["toy", "skewed"])
@pytest.mark.parametrize("p", [0.0, 0.05, 0.4, 1.0])
def test_shared_lists_give_the_same_results_as_the_earlier_code(maker, p):
    a, aq, b, bq, ids, qids, _, m, u, lists = setup(maker, p)
    assert to_run(*tail(lists), ids, qids) == dual_tail(a, aq, b, bq, ids, qids, m, u)
    assert to_run(*unpaired(lists, len(m) / len(ids)), ids, qids) == dual_tail_unpaired(a, aq, b, bq, ids, qids, m, u)
    if 0 < p < 1:
        pairs = [(lists.u_old[1], lists.m_new[1])]
        for qi, qid in enumerate(qids):
            want = rrf_merge([[ids[j] for j in r[qi]] for r in pairs[0]], 100)
            assert to_run(*rrf(lists), ids, qids)[qid] == pytest.approx(want)


@pytest.mark.parametrize("p", [0.1, 0.3, 0.8])
def test_rrf_always_takes_half_the_top_10_from_each_side(p):
    # both lists have at least 5 docs, so it can't depend on p, the query or the models
    *_, m, u, lists = setup(toy, p)
    _, rows = rrf(lists)
    assert (np.isin(rows[:, :10], m).sum(axis=1) == 5).all()


def test_who_wins_rrfs_ties():
    *_, ids, qids, qrels, m, u, lists = setup(toy, 0.3)
    old, new, tied = rrf(lists, first="old"), rrf(lists, first="new"), rrf(lists)
    assert np.isin(old[1][:, 0], u).all() and np.isin(new[1][:, 0], m).all()
    assert (tied[0][:, 0] == tied[0][:, 1]).all() and (np.diff(old[0], axis=1) < 0).all()
    # the same 10 docs every time, only their order changes
    assert (np.sort(old[1][:, :10]) == np.sort(new[1][:, :10])).all()
    # and the nudge is big enough to survive the evaluation: spelling out the order gives the same scores
    for s, r in (old, new):
        spelled_out = {q: {ids[d]: 100.0 - j for j, d in enumerate(row)} for q, row in zip(qids, r)}
        got, want = (evaluate(run, qrels)["per_query_ndcg"] for run in (to_run(s, r, ids, qids), spelled_out))
        assert got == want


def test_weight_zero_is_dual_tail_and_the_full_rebuild():
    a, aq, b, bq, ids, qids, _, m, u, lists = setup(skewed_toy, 0.3)
    got, want = fused(lists, *scorers(a, aq, b, bq), weight=0.0), tail(lists)
    assert (got[1][:, :10] == want[1][:, :10]).all()
    assert np.allclose(got[0], want[0], atol=1e-5)
    everything = search_lists(a, aq, b, bq, np.arange(len(ids)), np.array([], dtype=int))
    _, rows = fused(everything, *scorers(a, aq, b, bq), weight=0.0)
    assert (rows[:, :10] == search(b, bq, 100)[1][:, :10]).all()


def test_nothing_migrated_is_stale():
    a, aq, b, bq, ids, qids, *_ , lists = setup(toy, 0.0)
    assert to_run(*fused(lists, *scorers(a, aq, b, bq)), ids, qids) == to_run(*search(a, aq, 100), ids, qids)


def test_fused_scores_are_right_and_no_doc_shows_up_twice():
    a, aq, b, bq, ids, qids, _, m, u, lists = setup(toy, 0.4)
    old, new = scorers(a, aq, b, bq)
    fs, rows = fuse_migrated(lists, old, new, 0.3)
    assert np.isfinite(fs).all() and (np.diff(fs, axis=1) <= 0).all()
    assert all(len(set(r)) == len(r) for r in rows.tolist())
    assert np.isin(rows, m).all()
    # recompute one query by hand
    x, y = lists.m_old[0][0], lists.m_new[0][0]
    slope, icept = np.polyfit(x, y, 1)
    want = 0.7 * b[rows[0]] @ bq[0] + 0.3 * (icept + slope * (a[rows[0]] @ aq[0]))
    assert np.allclose(fs[0], want, atol=1e-4)


def test_two_noisy_models_together_beat_either():
    """Old and new model are the same space with independent noise, so averaging has to help."""
    rng = np.random.default_rng(0)
    truth = normalize(rng.standard_normal((800, 24)))
    q = normalize(truth[:200] + 0.05 * rng.standard_normal((200, 24)))
    noisy = [normalize(truth + 0.18 * rng.standard_normal(truth.shape)).astype(np.float32) for _ in range(2)]
    noisy_q = [normalize(q + 0.18 * rng.standard_normal(q.shape)).astype(np.float32) for _ in range(2)]
    (a, b), (aq, bq) = noisy, noisy_q
    ids, qids = [f"d{i}" for i in range(800)], [f"q{i}" for i in range(200)]
    qrels = {f"q{i}": {f"d{i}": 1} for i in range(200)}

    def ndcg(s, r):
        return evaluate(to_run(s, r, ids, qids), qrels)["ndcg@10"]
    stale, full = ndcg(*search(a, aq, 100)), ndcg(*search(b, bq, 100))
    everything = search_lists(a, aq, b, bq, np.arange(800), np.array([], dtype=int))
    both = ndcg(*fused(everything, *scorers(a, aq, b, bq), weight=0.5))
    assert both > max(stale, full) + 0.02
    m = migrated_ids(rng.permutation(800), 0.6)
    half = search_lists(a, aq, b, bq, m, np.setdiff1d(np.arange(800), m))
    assert ndcg(*fused(half, *scorers(a, aq, b, bq), weight=0.5)) > ndcg(*tail(half))


def test_fused_only_uses_vectors_it_would_have():
    a, aq, b, bq, ids, qids, _, m, u, lists = setup(skewed_toy, 0.3)
    bad = b.copy()
    bad[u] = normalize(np.random.default_rng(3).standard_normal(bad[u].shape)).astype(np.float32)
    ok = fused(lists, *scorers(a, aq, b, bq))
    wrecked = fused(search_lists(a, aq, bad, bq, m, u), *scorers(a, aq, bad, bq))
    assert (ok[1] == wrecked[1]).all() and (ok[0] == wrecked[0]).all()


def test_demand_order_puts_returned_docs_first():
    a, aq, *_ = toy()
    order = demand_order(a, aq[:5], seed=0, k=10)
    assert sorted(order) == list(range(len(a)))
    returned = np.unique(search(a, aq[:5], 10)[1])
    assert set(order[:len(returned)]) == set(returned)
    assert order[0] in search(a, aq[:5], 1)[1]                      # someone's top result comes first
    assert (demand_order(a, aq[:5], seed=0, k=10) == order).all()   # same seed, same order
    other = demand_order(a, aq[:5], seed=1, k=10)                   # a new seed only moves ties and unseen docs
    assert set(other[:len(returned)]) == set(returned) and not (other == order).all()


def test_expected_line():
    assert expected_line(0.4, 0.6, 0.0) == 0.4 and expected_line(0.4, 0.6, 1.0) == pytest.approx(0.6)
    assert expected_line(0.4, 0.6, 0.25) == pytest.approx(0.45)


def test_missing_hnsw_results_are_left_out():
    """Blank out some slots the way HNSW does and check nothing made up gets in."""
    a, aq, b, bq, ids, qids, _, m, u, lists = setup(skewed_toy, 0.3)

    def lose(part, every):
        s, r = part[0].copy(), part[1].copy()
        s[::every, -20:], r[::every, -20:] = MISSING, -1
        return s, r
    holes = Lists(lose(lists.u_old, 2), lose(lists.m_old, 3), lose(lists.m_new, 4))
    for s, r in (tail(holes), rrf(holes), fused(holes, *scorers(a, aq, b, bq))):
        assert ((r >= 0) == (s > MISSING)).all()
        for row in r.tolist():
            real = [x for x in row if x >= 0]
            assert len(set(real)) == len(real) and len(real) >= 80
    # queries that lost nothing (not a multiple of 2, 3 or 4) come out exactly the same
    for whole, holed in ((tail(lists), tail(holes)),
                         (fused(lists, *scorers(a, aq, b, bq)), fused(holes, *scorers(a, aq, b, bq)))):
        for q in (1, 5, 7, 11):
            assert (whole[1][q] == holed[1][q]).all() and np.allclose(whole[0][q], holed[0][q])
