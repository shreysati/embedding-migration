"""Tests for the paired significance tests."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stats import bootstrap_ci, holm, randomization_test  # noqa: E402


def test_clear_difference_is_significant():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 1, 300)
    x = y + 0.05 + rng.normal(0, 0.05, 300)
    assert randomization_test(x, y) < 0.001
    lo, hi = bootstrap_ci(x, y)
    assert 0.04 < lo < 0.05 < hi < 0.06


def test_no_difference_is_not_significant():
    rng = np.random.default_rng(1)
    y = rng.uniform(0, 1, 300)
    x = y + rng.normal(0, 0.05, 300)
    assert randomization_test(x, y) > 0.05
    lo, hi = bootstrap_ci(x, y)
    assert lo < 0 < hi


def test_identical_systems_give_p_one():
    x = np.linspace(0, 1, 50)
    assert randomization_test(x, x) == 1.0


def test_holm_matches_hand_example():
    # sorted p = 0.01, 0.02, 0.04 -> 3*0.01, 2*0.02, 1*0.04 = 0.03, 0.04, 0.04
    adj = holm([0.04, 0.01, 0.02])
    assert np.allclose(adj, [0.04, 0.03, 0.04])
