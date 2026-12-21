"""Paired significance tests over queries.

Both tests take two arrays of per-query scores, x and y, for the same queries in the
same order, and look at the differences d = x - y.

randomization_test: two-sided paired randomization (sign-flip) test, the usual choice
in IR evaluation (Smucker, Allan and Carterette, CIKM 2007). Under the null hypothesis
the two systems are interchangeable, so each difference is as likely to be +d as -d.

bootstrap_ci: percentile bootstrap confidence interval for the mean difference.
"""

import numpy as np


def randomization_test(x, y, n_iter=10000, seed=0):
    """Two-sided p-value for mean(x - y) == 0."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if not np.any(d):
        return 1.0
    rng = np.random.default_rng(seed)
    observed = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_iter, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    # +1 on both sides so the p-value is never exactly 0
    return float((np.sum(null >= observed - 1e-12) + 1) / (n_iter + 1))


def bootstrap_ci(x, y, n_iter=10000, alpha=0.05, seed=0):
    """(low, high) percentile interval for mean(x - y)."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_iter, len(d)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted
