"""Tests for the adapters and the E0 pipeline, on random vectors (no models, no downloads)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adapters import ProcrustesAdapter, TrainedAdapter, normalize, per_query_latency_us  # noqa: E402
from src.e0 import mrr_of_top1, recall_at_k, run_e0  # noqa: E402


def fake_spaces(n=3000, d_new=48, d_old=24, noise=0.0, seed=0):
    """A 'new' space and an 'old' one that's a fixed linear map of it (plus noise if asked)."""
    rng = np.random.default_rng(seed)
    new = normalize(rng.standard_normal((n, d_new))).astype(np.float32)
    m = rng.standard_normal((d_old, d_new)).astype(np.float32)
    old = new @ m.T + noise * rng.standard_normal((n, d_old)).astype(np.float32)
    return new, normalize(old).astype(np.float32)


def test_procrustes_recovers_a_rotation():
    rng = np.random.default_rng(1)
    new = normalize(rng.standard_normal((500, 32))).astype(np.float32)
    q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    old = (new @ q.T).astype(np.float32)
    ad = ProcrustesAdapter().fit(new, old)
    assert np.allclose(ad.transform(new), old, atol=1e-4)


def test_procrustes_handles_different_sizes():
    new, old = fake_spaces(d_new=48, d_old=24)
    ad = ProcrustesAdapter().fit(new, old)
    assert ad.R.shape == (24, 48)
    assert np.allclose(ad.R @ ad.R.T, np.eye(24), atol=1e-4)   # rows are orthonormal
    assert ad.transform(new[:5]).shape == (5, 24)


@pytest.mark.parametrize("kind", ["lowrank", "mlp"])
def test_trained_adapters_learn_the_map(kind):
    new, old = fake_spaces(n=2000, d_new=48, d_old=24)
    ad = TrainedAdapter(kind).fit(new, old, epochs=40, seed=0)
    before = np.mean((new[:, :24] - old) ** 2)        # any dumb guess
    after = np.mean((ad.transform(new) - old) ** 2)
    assert after < before / 5
    assert ad.history[-1] <= ad.history[0]


def test_early_stopping_cuts_training_short():
    rng = np.random.default_rng(0)
    new = rng.standard_normal((400, 16)).astype(np.float32)
    old = rng.standard_normal((400, 16)).astype(np.float32)   # nothing to learn, so val loss stalls
    ad = TrainedAdapter("mlp").fit(new, old, epochs=50, patience=3, lr=0.05)  # big steps, so it plateaus fast
    assert ad.epochs_run < 50


def test_recall_and_mrr():
    truth = np.array([[1, 2, 3], [4, 5, 6]])
    found = np.array([[1, 9, 3], [6, 4, 5]])
    assert recall_at_k(found, truth, k=3) == pytest.approx((2 / 3 + 1) / 2)
    assert mrr_of_top1(found, truth, k=3) == pytest.approx((1 + 1 / 2) / 2)


def test_latency_restores_thread_count():
    import torch
    new, old = fake_spaces(n=300)
    before = torch.get_num_threads()
    us = per_query_latency_us(ProcrustesAdapter().fit(new, old), new, n=50)
    assert us > 0 and torch.get_num_threads() == before


def test_run_e0_end_to_end():
    """When the old space is a rotation of the new one, both have the same neighbours,
    so a good adapter should get close to the new model's own recall."""
    rng = np.random.default_rng(0)
    new = normalize(rng.standard_normal((6000, 32))).astype(np.float32)
    q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    old = (new @ q.T).astype(np.float32)
    rows = run_e0(old[:5000], old[5000:], new[:5000], new[5000:], n_pairs=4000, seeds=(0,), log=lambda *a: None)
    by = {r["method"]: r for r in rows}
    assert set(by) == {"new_model_direct", "stale_old_model", "procrustes", "lowrank", "mlp"}
    assert by["new_model_direct"]["r10_arr"] == 1.0
    assert by["procrustes"]["r10_arr"] > 0.95
    assert by["mlp"]["r10_arr"] > 0.8 and by["lowrank"]["r10_arr"] > 0.8


def test_adapter_stays_near_stale_when_the_spaces_disagree():
    """If the two spaces disagree on who's a neighbour, mapping the query can't fix that:
    the adapter still searches the old model's doc vectors, so it ends up near the stale
    score. (When the spaces mostly agree and the new model reads queries better, an adapter
    can beat stale. ada-002 to 3-large does.)"""
    new, old = fake_spaces(n=6000, d_new=48, d_old=24, noise=0.02)
    rows = run_e0(old[:5000], old[5000:], new[:5000], new[5000:], n_pairs=4000, seeds=(0,), log=lambda *a: None)
    by = {r["method"]: r for r in rows}
    stale = by["stale_old_model"]["recall@10"]
    for kind in ("lowrank", "mlp"):
        assert abs(by[kind]["recall@10"] - stale) < 0.1
        # the translation itself is good, and against the old model's own neighbours it scores well
        assert by[kind]["cos_to_old_query"] > 0.9
        assert by[kind]["recall@10_old_truth"] > by[kind]["recall@10"] + 0.3
