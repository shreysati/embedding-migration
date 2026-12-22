"""E1: serving queries while only part of the corpus has been re-embedded.

The setup: every doc has an old-model vector (A). A migration re-embeds docs with
the new model (B) one by one, in some order. At fraction p, the first p*N docs in
that order (the set M) have both vectors, the rest (U) only have A.

Ways to answer a query at that point:

    stale           ignore the new model: A query, search all A vectors
    query_adapter   Drift-Adapter: map the B query into A space, search all A vectors
    dual_rrf        search A vectors of U with the A query and B vectors of M with the
                    B query, merge the two lists with reciprocal rank fusion
    dual_rrf_all_a  same, but the A list searches every doc (the old index is left
                    as it was, which is what most teams would actually do)
    mixed           one B-space index: real B vectors for M, A vectors of U mapped into
                    B space; search with the B query
    mixed_centered  mixed, but the mapped vectors are shifted so their mean matches the
                    mean of the real B vectors in M (see below)
    mixed_calibrated mixed, but the mapped vectors are rescaled so their scores are on
                    the same scale as real B scores (see below)
    dual_sized      the two lists of dual_rrf, merged by where each doc would rank in the
                    whole corpus: rank r in a list covering fraction f of the corpus counts
                    as roughly rank r / f overall. Uses ranks only
    dual_calibrated the two lists of dual_rrf, merged by score after putting the A scores
                    on the B scale for each query, matching mean and spread (see below)
    dual_tail       the same, but the A-to-B map is fitted on the top of each model's
                    ranking of M rather than on its average (see below)
    full_rebuild    everything re-embedded: B query, all B vectors (the target)

Why mixed_centered: some models (bge-small especially) put every vector near one common
direction, so any query scores high against any real B doc. Mapped vectors don't share
that offset, so real B docs win every comparison and the top 10 fills up with migrated
docs whether or not they're relevant. Matching the means removes that offset, but
re-normalizing afterwards undoes part of it, and the spread of scores still differs.

mixed_calibrated fixes both without re-normalizing. A mapped vector t becomes
mu_b + alpha * (t - mu_t), where mu_b and mu_t are the means of the real and mapped B
vectors over M, and alpha makes the spread of mapped scores equal the spread of real
scores. alpha is measured on M with other migrated docs standing in for queries, so it
uses no queries and no relevance labels. The inner-product index doesn't need unit
vectors, so this is still one ordinary index.

RRF has its own version of the problem: it treats rank 1 of a list over 5% of the corpus
the same as rank 1 of a list over 95%, so the small list gets far too many slots.
dual_sized corrects for list size using ranks alone. dual_calibrated uses scores: for
each query it scores a sample of migrated docs with both models (they have both
vectors), and uses the mean and spread of those scores to put every A score on the B
scale (a per-query z-score match, as in metasearch score normalization). Then the two
lists are merged by score, so a very strong match from either list can come first.

Matching mean and spread only works if the top of the two score distributions has the
same shape, and that's not guaranteed: on FiQA with bge-small it put almost no migrated
docs in the top 10. dual_tail fits the map where it matters. For each query it searches
M with both models (the old index still has M's A vectors). Rank r in both lists covers
the same docs at the same depth, so the r-th best A score over M should map to the r-th
best B score over M. A straight line fitted through those pairs turns U's A scores into
B scores.

The top10_from_m number recorded for every strategy shows whether any of this is
happening: with no bias it should be close to p.

Adapters are trained on the pairs in M only, since that's all a real system would have.
Search here is exact, so differences come from the strategy, not from HNSW (that's E2).
"""

import time

import faiss
import numpy as np

from .adapters import make_adapter, normalize

RRF_K = 60  # the usual constant from Cormack et al. (2009)


def migrated_ids(order, p):
    """The docs re-embedded so far: the first ceil(p * N) in the migration order.

    Using a prefix means each M contains the previous one, like a real migration.
    """
    n = int(np.ceil(p * len(order)))
    return np.sort(order[:n])


def search(doc_vecs, query_vecs, k):
    """Exact inner-product search. Returns (scores, row indices into doc_vecs)."""
    k = min(k, len(doc_vecs))
    index = faiss.IndexFlatIP(doc_vecs.shape[1])
    index.add(doc_vecs)
    return index.search(query_vecs, k)


def to_run(scores, idx, doc_ids, query_ids):
    """FAISS output to {query_id: {doc_id: score}}. idx indexes into doc_ids."""
    return {
        qid: {doc_ids[j]: float(s) for j, s in zip(idx[qi], scores[qi]) if j != -1}
        for qi, qid in enumerate(query_ids)
    }


def rrf_merge(lists, k=100):
    """Reciprocal rank fusion of several ranked lists of doc ids (one list per index, per query).

    Each doc gets sum of 1 / (60 + rank) over the lists it appears in. Returns the top k.
    """
    scores = {}
    for ranked in lists:
        for rank, doc in enumerate(ranked):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (RRF_K + rank + 1)
    top = sorted(scores.items(), key=lambda x: -x[1])[:k]
    return dict(top)


def sized_merge(lists, fracs, k=100):
    """Merge ranked lists that each cover a different share of the corpus.

    A doc at rank r (1-based) in a list covering fraction f is roughly at rank r / f in the
    whole corpus, so sort by that. Assumes each doc is in at most one list.
    """
    est = {}
    for ranked, f in zip(lists, fracs):
        for r, doc in enumerate(ranked, start=1):
            est[doc] = min(est.get(doc, np.inf), r / f)
    top = sorted(est.items(), key=lambda x: x[1])[:k]
    return {doc: 1.0 / pos for doc, pos in top}   # higher = better, for pytrec_eval


def share_from_m(run, m_ids, k=10):
    """Average share of each query's top k that are migrated docs."""
    if not run:
        return np.nan
    shares = []
    for docs in run.values():
        top = sorted(docs.items(), key=lambda x: -x[1])[:k]
        if top:
            shares.append(sum(d in m_ids for d, _ in top) / len(top))
    return float(np.mean(shares)) if shares else np.nan


def neighbour_agreement(a_docs, a_q, b_docs, b_q, k=10):
    """How much the two models agree on each query's top-k docs (overlap, averaged).

    Low agreement means the new model puts different docs on top, and a query adapter
    can't get to them: it still searches the old model's doc vectors. High agreement is
    not a cap, though. A mapped query can beat the old model's own query when the new
    model reads queries better (ada-002 to 3-large in E1).
    """
    k = min(k, len(a_docs))
    _, ia = search(a_docs, a_q, k)
    _, ib = search(b_docs, b_q, k)
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(ia, ib)]))


def run_stage(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, adapters=("procrustes",),
              k=100, seed=0, device="cpu"):
    """All five strategies at one migration stage. m = row indices of migrated docs.

    Returns {(strategy, adapter_kind): (run, info)} where run is ready for pytrec_eval
    and info has timing and cost numbers. stale and full_rebuild don't depend on the
    adapter, so their adapter_kind is None.
    """
    n = len(doc_ids)
    in_m = np.zeros(n, dtype=bool)
    in_m[m] = True
    u = np.where(~in_m)[0]
    a_mb = a_docs.shape[1] * 4 / 1e6  # MB per doc (float32)
    b_mb = b_docs.shape[1] * 4 / 1e6
    out = {}

    def timed(fn):
        t0 = time.perf_counter()
        res = fn()
        return res, 1000 * (time.perf_counter() - t0) / len(query_ids)

    # stale: never touches the new model
    (s, i), ms = timed(lambda: search(a_docs, a_q, k))
    out["stale", None] = (to_run(s, i, doc_ids, query_ids),
                          {"ms_per_query": ms, "index_mb": n * a_mb, "query_encodings": 1})

    # full rebuild: the target
    (s, i), ms = timed(lambda: search(b_docs, b_q, k))
    out["full_rebuild", None] = (to_run(s, i, doc_ids, query_ids),
                                 {"ms_per_query": ms, "index_mb": n * b_mb, "query_encodings": 1})

    # dual index (works even with M or U empty)
    def dual_lists(a_rows):
        lists, fracs = [[] for _ in query_ids], []
        for rows, docs, q in ((a_rows, a_docs, a_q), (m, b_docs, b_q)):
            if len(rows) == 0:
                continue
            fracs.append(len(rows) / n)
            _, idx = search(docs[rows], q, k)
            for qi in range(len(query_ids)):
                lists[qi].append([doc_ids[rows[j]] for j in idx[qi] if j != -1])
        return lists, fracs

    def dual(a_rows):
        lists, _ = dual_lists(a_rows)
        return {qid: rrf_merge(lists[qi], k) for qi, qid in enumerate(query_ids)}

    def dual_sized():
        lists, fracs = dual_lists(u)
        return {qid: sized_merge(lists[qi], fracs, k) for qi, qid in enumerate(query_ids)}

    run, ms = timed(dual_sized)
    out["dual_sized", None] = (run, {"ms_per_query": ms, "index_mb": len(u) * a_mb + len(m) * b_mb,
                                     "query_encodings": 2})
    run, ms = timed(lambda: dual_calibrated(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k, seed))
    out["dual_calibrated", None] = (run, {"ms_per_query": ms, "index_mb": len(u) * a_mb + len(m) * b_mb,
                                          "query_encodings": 2})
    run, ms = timed(lambda: dual_tail(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k))
    # keeps A vectors for every doc (the old index stays whole) plus B vectors for M
    out["dual_tail", None] = (run, {"ms_per_query": ms, "index_mb": n * a_mb + len(m) * b_mb,
                                    "query_encodings": 2})
    run, ms = timed(lambda: dual(u))
    out["dual_rrf", None] = (run, {"ms_per_query": ms, "index_mb": len(u) * a_mb + len(m) * b_mb,
                                   "query_encodings": 2})
    run, ms = timed(lambda: dual(np.arange(n)))
    out["dual_rrf_all_a", None] = (run, {"ms_per_query": ms, "index_mb": n * a_mb + len(m) * b_mb,
                                         "query_encodings": 2})

    # the adapter strategies need at least a couple of pairs to train on
    if len(m) < 2:
        return _add_shares(out, doc_ids, m)
    for kind in adapters:
        # query adapter: B query -> A space, search all A vectors
        to_a = _fit(kind, b_docs[m], a_docs[m], seed, device)
        mapped_q, map_ms = timed(lambda: to_a.transform(b_q))
        (s, i), ms = timed(lambda: search(a_docs, mapped_q, k))
        out["query_adapter", kind] = (to_run(s, i, doc_ids, query_ids),
                                      {"ms_per_query": ms + map_ms, "index_mb": n * a_mb,
                                       "query_encodings": 1})

        # mixed index: real B for M, A of U mapped into B space
        mixed, centered, calibrated = mixed_vectors(a_docs, b_docs, m, u, kind, seed, device)
        for name, vecs in (("mixed", mixed), ("mixed_centered", centered), ("mixed_calibrated", calibrated)):
            (s, i), ms = timed(lambda: search(vecs, b_q, k))
            out[name, kind] = (to_run(s, i, doc_ids, query_ids),
                               {"ms_per_query": ms, "index_mb": n * b_mb, "query_encodings": 1})
    return _add_shares(out, doc_ids, m)


def mixed_vectors(a_docs, b_docs, m, u, kind="procrustes", seed=0, device="cpu"):
    """The three mixed-index versions: plain, centred and calibrated.

    Each is a full (n, d_b) array: real B vectors for M, mapped A vectors for U.
    """
    mixed, centered, calibrated = b_docs.copy(), b_docs.copy(), b_docs.copy()
    if len(u):
        to_b = _fit(kind, a_docs[m], b_docs[m], seed, device)
        mapped_u = to_b.transform(a_docs[u])
        mapped_m = to_b.transform(a_docs[m])
        mixed[u] = mapped_u
        mu_b, mu_t = b_docs[m].mean(axis=0), mapped_m.mean(axis=0)
        # shift mapped vectors by (mean real B - mean mapped B), both measured on M
        centered[u] = normalize(mapped_u + (mu_b - mu_t))
        alpha = spread_ratio(b_docs[m], mapped_m, seed)
        calibrated[u] = mu_b + alpha * (mapped_u - mu_t)
    return mixed, centered, calibrated


def spread_ratio(real_b, mapped_b, seed=0, n_queries=500, n_docs=2000):
    """Scale that gives mapped-vector scores the same spread as real-vector scores.

    Some migrated docs act as stand-in queries (their real B vectors), a disjoint set of
    migrated docs act as targets. For each pair we have the score against the real
    vector (y) and against the mapped vector (x), both measured from the mean.

    This matches spreads (sqrt of sum y^2 / sum x^2) rather than fitting a regression
    slope. A regression slope shrinks mapped scores toward the mean, which is the right
    guess on average but means a mapped doc can never reach the top of a ranking.
    """
    n = len(real_b)
    if n < 4:
        return 1.0
    perm = np.random.default_rng(seed).permutation(n)
    half = n // 2
    q = real_b[perm[:min(half, n_queries)]]
    d = perm[half:half + n_docs]
    y = q @ (real_b[d] - real_b.mean(axis=0)).T
    x = q @ (mapped_b[d] - mapped_b.mean(axis=0)).T
    denom = float((x * x).sum())
    return float(np.sqrt((y * y).sum() / denom)) if denom > 0 else 1.0


def dual_calibrated(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k=100, seed=0, n_sample=1000):
    """Dual index merged by score, with each query's A scores moved onto its B scale.

    For each query, a sample S of migrated docs is scored with both models. An A score x
    becomes mean_B + std_B * (x - mean_A) / std_A, using that query's scores over S.
    """
    n = len(doc_ids)
    if len(u) == 0 or len(m) < 2:          # only one list: nothing to calibrate
        rows, docs, q = (m, b_docs, b_q) if len(u) == 0 else (np.arange(n), a_docs, a_q)
        s, i = search(docs[rows], q, k)
        return to_run(s, rows[i], doc_ids, query_ids)
    rng = np.random.default_rng(seed)
    sample = rng.choice(m, size=min(n_sample, len(m)), replace=False)
    xa, yb = a_q @ a_docs[sample].T, b_q @ b_docs[sample].T
    mu_a, sd_a = xa.mean(axis=1, keepdims=True), xa.std(axis=1, keepdims=True) + 1e-9
    mu_b, sd_b = yb.mean(axis=1, keepdims=True), yb.std(axis=1, keepdims=True)
    sa, ia = search(a_docs[u], a_q, k)
    sb, ib = search(b_docs[m], b_q, k)
    return _merge(mu_b + sd_b * (sa - mu_a) / sd_a, u[ia], sb, m[ib], doc_ids, query_ids, k)


def _merge(sa, ia_rows, sb, ib_rows, doc_ids, query_ids, k):
    """Merge two scored lists (already on one scale) and keep the top k per query."""
    scores = np.concatenate([sa, sb], axis=1)
    rows = np.concatenate([ia_rows, ib_rows], axis=1)
    top = np.argsort(-scores, axis=1)[:, :k]
    return to_run(np.take_along_axis(scores, top, 1), np.take_along_axis(rows, top, 1), doc_ids, query_ids)


def dual_tail(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k=100):
    """Dual index merged by score, with A scores mapped onto B's scale using the top of M.

    For each query: the best k A scores over M and the best k B scores over M give pairs
    (r-th best A, r-th best B). A least-squares line through them maps U's A scores.
    """
    n = len(doc_ids)
    if len(u) == 0 or len(m) < 3:
        rows, docs, q = (m, b_docs, b_q) if len(u) == 0 else (np.arange(n), a_docs, a_q)
        s, i = search(docs[rows], q, k)
        return to_run(s, rows[i], doc_ids, query_ids)
    x, _ = search(a_docs[m], a_q, k)             # sorted best first
    sb, ib = search(b_docs[m], b_q, k)
    y = sb
    xc, yc = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
    var = (xc * xc).sum(axis=1, keepdims=True)
    slope = np.where(var > 1e-12, (xc * yc).sum(axis=1, keepdims=True) / np.maximum(var, 1e-12), 1.0)
    icept = y.mean(axis=1, keepdims=True) - slope * x.mean(axis=1, keepdims=True)
    sa, ia = search(a_docs[u], a_q, k)
    return _merge(icept + slope * sa, u[ia], sb, m[ib], doc_ids, query_ids, k)


def _add_shares(out, doc_ids, m):
    m_ids = {doc_ids[j] for j in m}
    for key, (run, info) in out.items():
        info["top10_from_m"] = share_from_m(run, m_ids)
    return out


def _fit(kind, src, dst, seed, device):
    """Train an adapter that maps src vectors onto dst vectors."""
    ad = make_adapter(kind, device=device)
    if kind == "procrustes":
        return ad.fit(src, dst)
    return ad.fit(src, dst, seed=seed)

