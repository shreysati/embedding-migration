"""E3: the order in which documents get re-embedded.

Every function returns a permutation of 0..n-1. Migrating "the first ceil(p * n)" of it
gives the migrated set M at stage p, so later stages always contain earlier ones.

    random      shuffle (what E1 used)
    stratified  k-means on the old vectors, then every prefix takes each cluster in
                proportion to its size, so M looks like a small copy of the corpus
    coverage    greedy farthest-first: next, re-embed the docs least similar to anything
                already migrated. These are the docs an adapter has seen least like, and
                finding them needs only the old vectors, no trained model (unlike FastFill)
    clusters    (E4) whole k-means clusters one after another, so early on M is a few
                topics and U is everything else: the opposite of stratified
    demand      (E5) the docs past queries used go first. Needs a query log: we use the
                datasets' train and dev queries, never the test ones, and never their labels
    oracle      (E5) demand, but cheating: the log is the test queries. Only there to show how
                much better a perfect log could do

Orders only depend on the old vectors (and for demand, on the old model's vectors of the
logged queries), so they're cached per dataset and old model.
"""

from pathlib import Path

import faiss
import numpy as np

from .config import CACHE_DIR

ORDERS = ["random", "stratified", "coverage"]   # the E3 orders
ALL_ORDERS = ORDERS + ["clusters"]


def random_order(n, seed=0):
    return np.random.default_rng(seed).permutation(n)


def stratified_order(a_docs, seed=0, n_clusters=None):
    """Interleave clusters so any prefix samples each one in proportion to its size."""
    n = len(a_docs)
    k = n_clusters or max(10, int(np.sqrt(n)))
    km = faiss.Kmeans(a_docs.shape[1], k, niter=20, seed=seed, spherical=True, verbose=False)
    km.train(np.ascontiguousarray(a_docs, dtype=np.float32))
    _, labels = km.index.search(np.ascontiguousarray(a_docs, dtype=np.float32), 1)
    labels = labels[:, 0]
    rng = np.random.default_rng(seed)
    key = np.empty(n)
    for c in np.unique(labels):
        members = np.flatnonzero(labels == c)
        # i-th doc of a cluster of size s sits at position (i + jitter) / s along the order
        key[members] = (rng.permutation(len(members)) + rng.random(len(members))) / len(members)
    return np.argsort(key, kind="stable")


def coverage_order(a_docs, seed=0, step_frac=0.005, stop_frac=0.8, block=8192):
    """Farthest-first in steps of step_frac of the corpus, up to stop_frac; the rest at random.

    best[i] is doc i's highest cosine similarity to any migrated doc. Each step migrates the
    step docs with the lowest best, then updates best against just those docs.
    """
    n = len(a_docs)
    rng = np.random.default_rng(seed)
    step = max(1, int(round(step_frac * n)))
    stop = min(n, int(np.ceil(stop_frac * n)) + step)
    done = np.zeros(n, dtype=bool)
    best = np.full(n, -np.inf, dtype=np.float32)
    chosen = [np.array([rng.integers(n)])]
    while True:
        new = chosen[-1]
        done[new] = True
        for lo in range(0, n, block):   # blocks keep the similarity matrix small
            sims = a_docs[lo:lo + block] @ a_docs[new].T
            np.maximum(best[lo:lo + block], sims.max(axis=1), out=best[lo:lo + block])
        taken = int(done.sum())
        if taken >= stop:
            break
        cand = np.flatnonzero(~done)
        want = min(step, len(cand))
        pick = cand[np.argpartition(best[cand], want - 1)[:want]]
        chosen.append(pick[np.argsort(best[pick])])
    head = np.concatenate(chosen)
    rest = np.flatnonzero(~done)
    return np.concatenate([head, rng.permutation(rest)])


def cluster_order(a_docs, seed=0, n_clusters=10):
    """Whole clusters one after another, in a random cluster order, shuffled inside each.

    10 clusters, like the cluster order in PoTAS (Byun et al. 2026). Migrating topic by
    topic makes M and U as different as they can get, which is the hard case for any
    method that assumes the migrated docs look like the rest.
    """
    km = faiss.Kmeans(a_docs.shape[1], n_clusters, niter=20, seed=seed, spherical=True, verbose=False)
    km.train(np.ascontiguousarray(a_docs, dtype=np.float32))
    _, labels = km.index.search(np.ascontiguousarray(a_docs, dtype=np.float32), 1)
    labels = labels[:, 0]
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(np.flatnonzero(labels == c))
                           for c in rng.permutation(np.unique(labels))])


def demand_order(a_docs, log_q, seed=0, k=100, block=1000):
    """Docs the old model returned for past queries go first, ranked by how often and how high.

    A doc gets 1 / log2(rank + 1) for every logged query that has it in its top k, the same
    discount nDCG uses. Ties, and docs no query ever returned, are in random order.
    """
    n = len(a_docs)
    k = min(k, n)
    index = faiss.IndexFlatIP(a_docs.shape[1])
    index.add(np.ascontiguousarray(a_docs, dtype=np.float32))
    gain = 1.0 / np.log2(np.arange(k) + 2)
    score = np.zeros(n)
    for lo in range(0, len(log_q), block):
        _, i = index.search(np.ascontiguousarray(log_q[lo:lo + block], dtype=np.float32), k)
        np.add.at(score, i.ravel(), np.tile(gain, len(i)))
    return np.lexsort((np.random.default_rng(seed).random(n), -score))


def get_order(policy, dataset_name, old, a_docs, seed, cache_dir=CACHE_DIR):
    """The order for this dataset, old model, policy and seed, computed once and cached."""
    if policy == "random":
        return random_order(len(a_docs), seed)
    path = Path(cache_dir) / dataset_name / old / f"order_{policy}_{seed}.npy"
    if path.exists():
        order = np.load(path)
        if len(order) == len(a_docs):
            return order
    makers = {"stratified": stratified_order, "coverage": coverage_order, "clusters": cluster_order}
    order = makers[policy](a_docs, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, order)
    return order


def coverage_of(a_docs, m, seed=0, sample=2000, worst=False):
    """Best similarity from unmigrated docs (a sample) to the migrated set.

    Returns the average, or with worst=True the 5th percentile: how close the worst-covered
    5% of docs are to anything migrated. Farthest-first aims at the second one (it is the
    greedy k-center method), which is not the same as raising the average.
    """
    u = np.setdiff1d(np.arange(len(a_docs)), m)
    if len(u) == 0 or len(m) == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    u = rng.choice(u, size=min(sample, len(u)), replace=False)
    index = faiss.IndexFlatIP(a_docs.shape[1])
    index.add(np.ascontiguousarray(a_docs[m], dtype=np.float32))
    s, _ = index.search(np.ascontiguousarray(a_docs[u], dtype=np.float32), 1)
    return float(np.percentile(s[:, 0], 5)) if worst else float(s[:, 0].mean())
