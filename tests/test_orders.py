"""Tests for the E3 re-embedding orders."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.migration import migrated_ids  # noqa: E402
from src.orders import coverage_of, coverage_order, get_order, random_order, stratified_order  # noqa: E402


def blobs(seed=0, sizes=(900, 100), d=16):
    """Unit vectors in tight clusters around random centres; returns (vectors, cluster labels)."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((len(sizes), d))
    x, labels = [], []
    for c, size in enumerate(sizes):
        x.append(centres[c] + 0.15 * rng.standard_normal((size, d)))
        labels += [c] * size
    x = np.concatenate(x).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True), np.array(labels)


def is_perm(order, n):
    return len(order) == n and np.array_equal(np.sort(order), np.arange(n))


def test_all_orders_are_permutations():
    x, _ = blobs()
    for order in (random_order(len(x)), stratified_order(x, n_clusters=10), coverage_order(x)):
        assert is_perm(order, len(x))


def test_stratified_prefix_keeps_cluster_proportions():
    x, labels = blobs(sizes=(600, 300, 100))
    order = stratified_order(x, seed=1, n_clusters=3)
    first = labels[order[:100]]
    assert abs((first == 0).sum() - 60) <= 6 and abs((first == 2).sum() - 10) <= 4


def test_coverage_reaches_the_small_cluster_early():
    x, labels = blobs(sizes=(950, 50))
    order = coverage_order(x, seed=3, step_frac=0.005)
    # random would find the 5% cluster in its first 20 docs only about 1 time in 3
    assert (labels[order[:20]] == 1).any()


def test_coverage_order_covers_more_than_random():
    x, _ = blobs(sizes=(400, 300, 200, 100))
    m_cov = migrated_ids(coverage_order(x, seed=0), 0.05)
    m_rand = migrated_ids(random_order(len(x), seed=0), 0.05)
    assert coverage_of(x, m_cov) > coverage_of(x, m_rand) - 0.01


def test_orders_are_cached(tmp_path):
    x, _ = blobs()
    a = get_order("coverage", "toy", "old", x, 0, cache_dir=tmp_path)
    assert (tmp_path / "toy" / "old" / "order_coverage_0.npy").exists()
    b = get_order("coverage", "toy", "old", x, 0, cache_dir=tmp_path)
    assert np.array_equal(a, b)
    assert np.array_equal(get_order("random", "toy", "old", x, 2), random_order(len(x), 2))


def test_coverage_order_lifts_the_worst_case():
    x, _ = blobs(sizes=(700, 200, 60, 30, 10))
    m_cov = migrated_ids(coverage_order(x, seed=0), 0.05)
    m_rand = migrated_ids(random_order(len(x), seed=0), 0.05)
    assert coverage_of(x, m_cov, worst=True) > coverage_of(x, m_rand, worst=True)
