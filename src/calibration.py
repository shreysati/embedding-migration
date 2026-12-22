"""E4: where the calibration sample comes from.

dual_tail and dual_calibrated put old-model (A) scores on the new model's (B) scale using
the migrated docs M, scored by both models. That only works because our old index stays
whole: every migrated doc still has its A vector. Two concurrent pieces of work get a
calibration sample other ways, so E4 runs all of them side by side.

    keep a sample (ours): the migrated docs themselves, scored by both models
        dual_tail        line through the r-th best A and r-th best B scores over M (E1)
        dual_calibrated  mean and spread of both models' scores over a sample of M (E1)

    buy a sample: a fixed random reference set R, re-embedded up front and kept under both
    models, as in Weaviate's "reference z-score fusion" (Trengrove, Dec 2026)
        dual_refz        their recipe: each list's scores become z-scores, using the mean
                         and spread of the query's top 50 scores over R under that model
        dual_tail_ref    dual_tail's line, but fitted on R instead of M

    no sample: no doc is scored by both models, as in PoTAS (Byun, Chang and Moon, 2026)
        dual_tail_unpaired  match the top of A's ranking of U to the top of B's ranking of
                         M. The depths follow the partition sizes (k * (1 - p) from U, k * p
                         from M) so both tails cover the same share of their partition, and
                         the scale is pooled over queries. This is in the spirit of PoTAS,
                         not a copy: no backward adapter, no shrinkage, no training.

Everything except dual_tail searches the old vectors of U only, the way an in-place
migration would. Matching the top of U to the top of M assumes the two look alike, which
is true for a random order but not for an order that migrates whole topics first. That's
the point of running these under the clusters order too.

R's size follows the Weaviate post: 5,000 docs, or 10% of a corpus under 50,000 docs. For
our smaller corpora that's 10% of the corpus re-embedded before the migration starts.
"""

import numpy as np

from .migration import _merge, dual_calibrated, dual_tail, rrf_merge, search, share_from_m, to_run

E4_STRATEGIES = ["stale", "full_rebuild", "dual_rrf", "dual_calibrated", "dual_tail",
                 "dual_refz", "dual_tail_ref", "dual_tail_unpaired"]


def reference_rows(n, seed=0, size=5000, small_corpus=50000, small_frac=0.10):
    """The fixed reference set R: random rows, sized the way the Weaviate post does it."""
    size = size if n >= small_corpus else max(2, int(round(small_frac * n)))
    rng = np.random.default_rng(seed + 1000)   # not the same draw as the migration order
    return np.sort(rng.choice(n, size=min(size, n), replace=False))


def _one_list(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k):
    """Nothing to merge: before anything is migrated, or after everything is."""
    rows, docs, q = (m, b_docs, b_q) if len(u) == 0 else (np.arange(len(doc_ids)), a_docs, a_q)
    s, i = search(docs[rows], q, k)
    return to_run(s, rows[i], doc_ids, query_ids)


def _rank_line(x, y):
    """Least-squares line through (r-th best x, r-th best y), per query. Same fit as dual_tail."""
    xc, yc = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
    var = (xc * xc).sum(axis=1, keepdims=True)
    slope = np.where(var > 1e-12, (xc * yc).sum(axis=1, keepdims=True) / np.maximum(var, 1e-12), 1.0)
    icept = y.mean(axis=1, keepdims=True) - slope * x.mean(axis=1, keepdims=True)
    return slope, icept


def _top_stats(scores, top):
    """Mean and spread of each row's top `top` values."""
    top = min(top, scores.shape[1])
    best = -np.partition(-scores, top - 1, axis=1)[:, :top]
    return best.mean(axis=1, keepdims=True), best.std(axis=1, keepdims=True) + 1e-9


def dual_refz(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, ref, k=100, top=50):
    """Weaviate's reference z-score fusion: z-score each list against the query's top scores over R."""
    if len(u) == 0 or len(m) == 0:
        return _one_list(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k)
    mu_a, sd_a = _top_stats(a_q @ a_docs[ref].T, top)
    mu_b, sd_b = _top_stats(b_q @ b_docs[ref].T, top)
    sa, ia = search(a_docs[u], a_q, k)
    sb, ib = search(b_docs[m], b_q, k)
    return _merge((sa - mu_a) / sd_a, u[ia], (sb - mu_b) / sd_b, m[ib], doc_ids, query_ids, k)


def dual_tail_ref(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, ref, k=100):
    """dual_tail's line, fitted on the reference set R instead of on M."""
    if len(u) == 0 or len(m) == 0:
        return _one_list(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k)
    x, _ = search(a_docs[ref], a_q, k)   # both sorted best first
    y, _ = search(b_docs[ref], b_q, k)
    slope, icept = _rank_line(x, y)
    sa, ia = search(a_docs[u], a_q, k)
    sb, ib = search(b_docs[m], b_q, k)
    return _merge(icept + slope * sa, u[ia], sb, m[ib], doc_ids, query_ids, k)


def dual_tail_unpaired(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k=100, min_depth=2):
    """Match the top of A over U to the top of B over M, with no doc scored by both models.

    Depth k * (1 - p) in U and k * p in M, so at p = 0.05 we compare U's top 95 with M's
    top 5: both are roughly the top 100 / n of their partition. Each query gets its own
    mean match, the scale is shared by all queries (one query's top 5 is too few to
    measure a spread from).
    """
    if len(u) == 0 or len(m) < min_depth:
        return _one_list(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k)
    p = len(m) / len(doc_ids)
    sa, ia = search(a_docs[u], a_q, k)
    sb, ib = search(b_docs[m], b_q, k)
    k_m = int(min(sb.shape[1], max(min_depth, round(k * p))))
    k_u = int(min(sa.shape[1], max(min_depth, round(k * (1 - p)))))
    tail_a, tail_b = sa[:, :k_u], sb[:, :k_m]
    var_a, var_b = tail_a.var(axis=1).mean(), tail_b.var(axis=1).mean()
    scale = float(np.sqrt(var_b / var_a)) if var_a > 1e-12 else 1.0
    mapped = tail_b.mean(axis=1, keepdims=True) + scale * (sa - tail_a.mean(axis=1, keepdims=True))
    return _merge(mapped, u[ia], sb, m[ib], doc_ids, query_ids, k)


def run_stage_e4(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, ref, k=100, seed=0):
    """Every E4 strategy at one stage. Returns {strategy: (run, info)}, info has top10_from_m.

    stale, full_rebuild, dual_rrf, dual_calibrated and dual_tail are computed exactly as in
    E1, so with the random order these rows should match E1 and E3 to the last digit.
    """
    n = len(doc_ids)
    in_m = np.zeros(n, dtype=bool)
    in_m[m] = True
    u = np.flatnonzero(~in_m)
    runs = {}
    s, i = search(a_docs, a_q, k)
    runs["stale"] = to_run(s, i, doc_ids, query_ids)
    s, i = search(b_docs, b_q, k)
    runs["full_rebuild"] = to_run(s, i, doc_ids, query_ids)

    lists = [[] for _ in query_ids]   # E1's dual_rrf: A over U and B over M, merged by RRF
    for rows, docs, q in ((u, a_docs, a_q), (m, b_docs, b_q)):
        if len(rows) == 0:
            continue
        _, idx = search(docs[rows], q, k)
        for qi in range(len(query_ids)):
            lists[qi].append([doc_ids[rows[j]] for j in idx[qi] if j != -1])
    runs["dual_rrf"] = {qid: rrf_merge(lists[qi], k) for qi, qid in enumerate(query_ids)}

    runs["dual_calibrated"] = dual_calibrated(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k, seed)
    runs["dual_tail"] = dual_tail(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k)
    runs["dual_refz"] = dual_refz(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, ref, k)
    runs["dual_tail_ref"] = dual_tail_ref(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, ref, k)
    runs["dual_tail_unpaired"] = dual_tail_unpaired(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, k)

    m_ids = {doc_ids[j] for j in m}
    return {name: (run, {"top10_from_m": share_from_m(run, m_ids)}) for name, run in runs.items()}
