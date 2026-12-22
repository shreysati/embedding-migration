"""E2: the E1 strategies on HNSW indexes instead of exact search.

What a real deployment would have mid-migration:

    old index   one HNSW graph over the A vectors of every doc, built before the migration
                and never touched. Searches that need only U (or only M) use a filter.
    new index   an HNSW graph over the B vectors of migrated docs. Docs are added as they
                get re-embedded, so it grows; nothing is rebuilt.
    mixed index an HNSW graph over real B vectors for M and calibrated mapped vectors for U.
                The mapping is refitted as M grows, so this one has to be rebuilt at every stage.

Filtered HNSW search is the weak spot to watch: when the filter lets few docs through (U near
the end of a migration, M near the start), the graph walk can end before finding k of them.
FAISS then returns fewer results, padded with -1.

dual_tail_hybrid handles that the way vector databases usually do: when a filter lets fewer
than FLAT_BELOW of the docs through, skip the graph and scan those docs exactly. Few docs
pass, so the scan is cheap.
"""

import time

import faiss
import numpy as np

from .migration import RRF_K, _merge, to_run

MISSING = -1e30   # FAISS pads missing results with about -3.4e38
FLAT_BELOW = 0.10  # scan exactly when a filter keeps under 10% of docs (set before running E2 on FiQA/NFCorpus)


def build_hnsw(vecs, M=32, ef_construction=200):
    index = faiss.IndexHNSWFlat(vecs.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(np.ascontiguousarray(vecs, dtype=np.float32))
    return index


class GrowingIndex:
    """HNSW over the B vectors of migrated docs, added in migration order.

    FAISS numbers vectors 0, 1, 2... in the order they're added, so `rows` maps those
    numbers back to rows of the full doc list.
    """

    def __init__(self, dim, M=32, ef_construction=200):
        self.index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = ef_construction
        self.rows = np.empty(0, dtype=np.int64)

    def add(self, b_docs, new_rows):
        new_rows = np.asarray(new_rows, dtype=np.int64)
        if len(new_rows):
            self.index.add(np.ascontiguousarray(b_docs[new_rows], dtype=np.float32))
            self.rows = np.concatenate([self.rows, new_rows])

    def search(self, q, k, ef):
        s, i = search(self.index, q, k, ef)
        return s, np.where(i >= 0, self.rows[np.maximum(i, 0)], -1)


def search(index, q, k, ef, allowed=None, n=None):
    """HNSW search, optionally restricted to the rows in `allowed` (out of n)."""
    ef = max(ef, k)
    if allowed is None:
        index.hnsw.efSearch = ef
        return index.search(q, k)
    mask = np.zeros(n, dtype=bool)
    mask[allowed] = True
    bitmap = np.packbits(mask, bitorder="little")   # must stay alive while FAISS reads it
    sel = faiss.IDSelectorBitmap(n, faiss.swig_ptr(bitmap))
    return index.search(q, k, params=faiss.SearchParametersHNSW(sel=sel, efSearch=ef))


def tail_line(x, y):
    """Per-query line mapping A scores to B scores, from the r-th best of each over M.

    x, y: (n_queries, k) scores sorted best first, with MISSING where HNSW found fewer
    than k. Only ranks present in both lists are used. With fewer than 3 usable ranks the
    map falls back to the identity.
    """
    n_q = len(x)
    slope, icept = np.ones((n_q, 1)), np.zeros((n_q, 1))
    for qi in range(n_q):
        r = int(min((x[qi] > MISSING).sum(), (y[qi] > MISSING).sum()))
        if r < 3:
            continue
        xs, ys = x[qi, :r], y[qi, :r]
        xc = xs - xs.mean()
        var = float(xc @ xc)
        if var > 1e-12:
            slope[qi] = float(xc @ (ys - ys.mean())) / var
            icept[qi] = ys.mean() - slope[qi] * xs.mean()
    return slope, icept


def flat_search(vecs, q, k, rows):
    """Exact top k over vecs[rows], returned as rows of the full doc list."""
    scores = q @ vecs[rows].T
    kk = min(k, len(rows))
    top = np.argpartition(-scores, kk - 1, axis=1)[:, :kk]
    order = np.argsort(-np.take_along_axis(scores, top, 1), axis=1)
    top = np.take_along_axis(top, order, 1)
    s, i = np.take_along_axis(scores, top, 1), rows[top]
    if kk < k:   # pad like FAISS does
        s = np.pad(s, ((0, 0), (0, k - kk)), constant_values=-3.4e38)
        i = np.pad(i, ((0, 0), (0, k - kk)), constant_values=-1)
    return s.astype(np.float32), i


def run_stage_hnsw(a_index, b_full, b_m, mixed_index, a_q, b_q, doc_ids, query_ids, m, u, k=100, ef=64,
                   a_docs=None, b_docs=None, flat_below=FLAT_BELOW):
    """Each strategy at one stage and one efSearch. Returns {strategy: (run, info)}.

    With a_docs and b_docs given, also runs dual_tail_hybrid, which scans exactly any list
    whose filter keeps under flat_below of the docs.

    info has ms_per_query and `short`: of the results that could exist (k, or fewer if the
    searched set is smaller), the share HNSW failed to return.
    """
    n = len(doc_ids)
    out = {}

    def timed(fn):
        t0 = time.perf_counter()
        res = fn()
        return res, 1000 * (time.perf_counter() - t0) / len(query_ids)

    def short(*lists):
        """lists: (idx, size of the set searched) pairs."""
        missing = possible = 0
        for idx, size in lists:
            want = min(k, size)
            found = (idx[:, :want] >= 0).sum()
            missing += want * len(idx) - found
            possible += want * len(idx)
        return float(missing / possible) if possible else 0.0

    (s, i), ms = timed(lambda: search(a_index, a_q, k, ef))
    out["stale"] = (to_run(s, i, doc_ids, query_ids), {"ms_per_query": ms, "short": short((i, n))})
    (s, i), ms = timed(lambda: search(b_full, b_q, k, ef))
    out["full_rebuild"] = (to_run(s, i, doc_ids, query_ids), {"ms_per_query": ms, "short": short((i, n))})
    if mixed_index is not None:
        (s, i), ms = timed(lambda: search(mixed_index, b_q, k, ef))
        out["mixed_calibrated"] = (to_run(s, i, doc_ids, query_ids), {"ms_per_query": ms, "short": short((i, n))})

    if len(m) < 3 or len(u) == 0:
        return out

    def dual():
        sa, ia = search(a_index, a_q, k, ef, allowed=u, n=n)       # old index, unmigrated docs only
        sm, im = search(a_index, a_q, k, ef, allowed=m, n=n)       # old index, migrated docs only
        sb, ib = b_m.search(b_q, k, ef)                            # new index
        return sa, ia, sm, im, sb, ib
    (sa, ia, sm, im, sb, ib), ms_lists = timed(dual)

    def tail_merge(sa, ia, sm, sb, ib):
        slope, icept = tail_line(sm, sb)
        sa_mapped = np.where(ia >= 0, icept + slope * sa, -np.inf)
        sb_clean = np.where(ib >= 0, sb, -np.inf)
        return _merge(sa_mapped, ia, sb_clean, ib, doc_ids, query_ids, k)

    run, ms_fit = timed(lambda: tail_merge(sa, ia, sm, sb, ib))
    missing = short((ia, len(u)), (im, len(m)), (ib, len(m)))
    out["dual_tail"] = (run, {"ms_per_query": ms_lists + ms_fit, "short": missing})

    if a_docs is not None and b_docs is not None:
        # same lists, but any list over a small set is scanned exactly instead of filtered
        small_u, small_m = len(u) / n < flat_below, len(m) / n < flat_below

        def hybrid():
            hu = flat_search(a_docs, a_q, k, u) if small_u else (sa, ia)
            hm = flat_search(a_docs, a_q, k, m) if small_m else (sm, im)
            hb = flat_search(b_docs, b_q, k, m) if small_m else (sb, ib)
            return hu, hm, hb
        ((hsa, hia), (hsm, him), (hsb, hib)), ms_swap = timed(hybrid)
        # time = the graph searches still used + the scans that replaced the others
        ms_graph = ms_lists * (3 - small_u - 2 * small_m) / 3
        run, ms_fit = timed(lambda: tail_merge(hsa, hia, hsm, hsb, hib))
        out["dual_tail_hybrid"] = (run, {"ms_per_query": ms_graph + ms_swap + ms_fit,
                                         "short": short((hia, len(u)), (him, len(m)), (hib, len(m)))})

    # RRF over the same two lists (no need for the M-filtered old search)
    rrf = {}
    for qi, qid in enumerate(query_ids):
        scores = {}
        for rows in (ia[qi], ib[qi]):
            for rank, j in enumerate(r for r in rows if r >= 0):
                scores[doc_ids[j]] = scores.get(doc_ids[j], 0.0) + 1.0 / (RRF_K + rank + 1)
        rrf[qid] = dict(sorted(scores.items(), key=lambda x: -x[1])[:k])
    out["dual_rrf"] = (rrf, {"ms_per_query": ms_lists, "short": short((ia, len(u)), (ib, len(m)))})
    return out


def top10_overlap(run_a, run_b, k=10):
    """Average share of top-k docs two runs have in common: how close HNSW got to exact."""
    shares = []
    for qid, docs in run_a.items():
        a = {d for d, _ in sorted(docs.items(), key=lambda x: -x[1])[:k]}
        b = {d for d, _ in sorted(run_b.get(qid, {}).items(), key=lambda x: -x[1])[:k]}
        if a or b:
            shares.append(len(a & b) / k)
    return float(np.mean(shares)) if shares else np.nan


def split_overlap(run, exact, m_ids, k=10):
    """HNSW recall of exact search's top k, split into migrated (native) and unmigrated docs.

    For the mixed index the unmigrated docs are the translated vectors, so this is RQ2:
    are translated docs harder for the graph to find? Pooled over queries.
    """
    hit = {True: 0, False: 0}
    total = {True: 0, False: 0}
    for qid, docs in exact.items():
        want = [d for d, _ in sorted(docs.items(), key=lambda x: -x[1])[:k]]
        got = {d for d, _ in sorted(run.get(qid, {}).items(), key=lambda x: -x[1])[:k]}
        for d in want:
            native = d in m_ids
            total[native] += 1
            hit[native] += d in got
    native = hit[True] / total[True] if total[True] else np.nan
    translated = hit[False] / total[False] if total[False] else np.nan
    return native, translated
