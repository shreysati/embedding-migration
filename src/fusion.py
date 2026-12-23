"""E5: getting above the straight line.

With a random order and a well calibrated merge, a query's relevant docs are ranked by the new
model if they're migrated and by the old one if they aren't, so quality at stage p is about

    stale + p * (full rebuild - stale)

a straight line between the two ends. dual_tail sits on it (E1). Two things can beat it:

    which docs go first   if the migrated docs are the ones queries ask for, more than a share p of
                          each top 10 is ranked by the new model. See demand_order in src/orders.py
    using both scores     our old index stays whole, so a migrated doc has an old vector AND a new
                          one. dual_tail only uses the old one for calibration. dual_fused also
                          ranks with it: the two models make different mistakes, and averaging
                          their scores cancels some of them

dual_fused, for each query:
    1. fit dual_tail's line over M: old score -> new model's scale
    2. a migrated doc scores (1 - w) * new score + w * line(old score)
    3. fit a second line over M, from the r-th best old score to the r-th best fused score, and
       use it to put unmigrated docs (which only have an old score) on the fused scale
    4. merge by score

It needs the same three searches as dual_tail, plus a few dot products: a doc found by only one
of the two searches over M needs its other score too.

w = 0.3 was fixed before running this on BEIR, from a small pilot on SQuAD.

Once p = 1 there's nothing left to calibrate, and dual_fused is "keep both vectors for every doc".
That isn't the full rebuild: it's what you'd have if you finished the migration but didn't throw
the old index away.

Two more pieces are for E6, where a doc's old vector is swapped for a small code once the doc is
migrated (see src/compress.py):

    recode_unmigrated   codes give lower scores than the vectors they came from, so a line fitted on
                        migrated docs' codes is wrong for unmigrated docs' full vectors. This fits
                        another line in between, on docs that have both
    rerank              after the migration: search the new index only, and add the old model's
                        opinion of the top 100 from their codes

Everything here takes the three searches as input, so exact search, HNSW and precomputed score
matrices can all share it. HNSW sometimes finds fewer docs than asked for. Those slots have row -1
and score MISSING, the lines are fitted without them, and they never make it into a result.
"""

from dataclasses import dataclass

import numpy as np

from .calibration import _rank_line
from .migration import RRF_K, search

OLD_WEIGHT = 0.3
MISSING = -1e30
TIE = 1e-6          # much smaller than the gap between two neighbouring ranks in RRF


@dataclass
class Lists:
    """The three searches behind every two-index strategy, each sorted best first.

    Scores are (n_queries, k) arrays, rows are the matching doc numbers. A list is None when
    there's nothing to search (nothing migrated yet, or everything migrated).
    """
    u_old: tuple | None    # old index, unmigrated docs
    m_old: tuple | None    # old index, migrated docs
    m_new: tuple | None    # new index, migrated docs


def search_lists(a_docs, a_q, b_docs, b_q, m, u, k=100):
    """The three searches, done exactly."""
    def one(docs, q, rows):
        if len(rows) == 0:
            return None
        s, i = search(docs[rows], q, k)
        return s, rows[i]
    return Lists(one(a_docs, a_q, u), one(a_docs, a_q, m), one(b_docs, b_q, m))


def pair_scores(docs, q, rows, block=32):
    """Score of each query against its own list of docs. rows is (n_queries, n), result has the same shape."""
    out = np.empty(rows.shape, dtype=np.float32)
    for lo in range(0, len(q), block):   # blocks, because docs[rows] is big for 3072-d vectors
        out[lo:lo + block] = np.einsum("qnd,qd->qn", docs[rows[lo:lo + block]], q[lo:lo + block])
    return np.where(rows >= 0, out, np.float32(MISSING))


def fit_line(x, y):
    """dual_tail's line from the r-th best x to the r-th best y, per query, skipping missing slots."""
    ok = (x > MISSING) & (y > MISSING)
    if ok.all():
        return _rank_line(x, y)
    slope, icept = np.ones((len(x), 1)), np.zeros((len(x), 1))
    for i in np.flatnonzero(ok.sum(axis=1) >= 3):   # fewer than 3 points: leave the score as it is
        a, b = _rank_line(x[i:i + 1, ok[i]], y[i:i + 1, ok[i]])
        slope[i], icept[i] = a[0], b[0]
    return slope, icept


def on_line(slope, icept, s):
    """Scores moved onto the other scale, with missing ones kept at the very bottom."""
    return np.where(s > MISSING, icept + slope * s, MISSING)


def merge_lists(parts, k=100):
    """Put scored lists (already on one scale) together and keep the best k per query."""
    s = np.concatenate([p[0] for p in parts], axis=1)
    r = np.concatenate([p[1] for p in parts], axis=1)
    top = np.argsort(-s, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(s, top, 1), np.take_along_axis(r, top, 1)


def only_list(lists):
    """The one list to return when there's nothing to merge, or None if there is."""
    if lists.m_new is None or lists.m_new[0].shape[1] < 3:
        return lists.u_old
    return lists.m_new if lists.u_old is None else None


def tail(lists, k=100):
    """dual_tail: one line per query, from old scores to new scores, fitted on the top of M."""
    done = only_list(lists)
    if done is not None:
        return done
    line = fit_line(lists.m_old[0], lists.m_new[0])
    s, r = lists.u_old
    return merge_lists([(on_line(*line, s), r), lists.m_new], k)


def rrf(lists, k=100, first=None):
    """Reciprocal rank fusion of the unmigrated docs' list and the migrated docs' list.

    No doc is in both lists, so the r-th doc of each gets the same 1 / (60 + r) and the merged
    list just alternates between them: half the top 10 comes from each side, whatever p is.

    It also means the r-th docs are tied, and RRF doesn't say which one goes first. With
    first=None they stay tied and the evaluation goes by doc id, which is as good as random.
    first="old" always starts with the unmigrated docs' list, first="new" with the migrated ones'.
    """
    done = only_list(lists)
    if done is not None:
        return done
    parts = []
    for side, (s, r) in (("old", lists.u_old), ("new", lists.m_new)):
        score = 1.0 / (RRF_K + 1 + np.arange(s.shape[1])) + (TIE if side == first else 0.0)
        parts.append((np.where(r >= 0, score, MISSING), r))
    return merge_lists(parts, k)


def unpaired(lists, p, k=100, min_depth=2):
    """Tail matching without any doc scored by both models (same as calibration.dual_tail_unpaired)."""
    done = only_list(lists)
    if done is not None:
        return done
    (sa, ra), (sb, _) = lists.u_old, lists.m_new
    k_m = int(min(sb.shape[1], max(min_depth, round(k * p))))
    k_u = int(min(sa.shape[1], max(min_depth, round(k * (1 - p)))))
    ta, tb = sa[:, :k_u], sb[:, :k_m]
    var_a, var_b = ta.var(axis=1).mean(), tb.var(axis=1).mean()
    scale = float(np.sqrt(var_b / var_a)) if var_a > 1e-12 else 1.0
    mapped = tb.mean(axis=1, keepdims=True) + scale * (sa - ta.mean(axis=1, keepdims=True))
    return merge_lists([(mapped, ra), lists.m_new], k)


def fuse_migrated(lists, old_score, new_score, weight=OLD_WEIGHT):
    """Both models' scores for the migrated docs that either model puts near the top.

    old_score and new_score take a (n_queries, n) array of doc rows and return those scores.
    Returns (fused scores, rows), best first.
    """
    (x, ja), (y, jb) = lists.m_old, lists.m_new
    line = fit_line(x, y)
    rows = np.concatenate([ja, jb], axis=1)
    old = np.concatenate([x, old_score(jb)], axis=1)
    new = np.concatenate([new_score(ja), y], axis=1)
    both = (old > MISSING) & (new > MISSING)
    fused = np.where(both, (1 - weight) * new + weight * on_line(*line, old), MISSING)
    # a doc found by both searches is in there twice: keep one copy
    order = np.argsort(rows, axis=1, kind="stable")
    r, f = np.take_along_axis(rows, order, 1), np.take_along_axis(fused, order, 1)
    twice = np.zeros_like(both)
    twice[:, 1:] = r[:, 1:] == r[:, :-1]
    f, r = np.where(twice, MISSING, f), np.where(twice, -1, r)
    top = np.argsort(-f, axis=1, kind="stable")[:, :x.shape[1]]   # there are at least this many different docs
    return np.take_along_axis(f, top, 1), np.take_along_axis(r, top, 1)


def fused(lists, old_score, new_score, weight=OLD_WEIGHT, k=100):
    """dual_fused: dual_tail, but migrated docs are ranked by both models' scores."""
    if lists.m_new is None or lists.m_new[0].shape[1] < 3:
        return lists.u_old
    fs, fr = fuse_migrated(lists, old_score, new_score, weight)
    if lists.u_old is None:
        return fs, fr
    line = fit_line(lists.m_old[0], fs)
    s, r = lists.u_old
    return merge_lists([(on_line(*line, s), r), (fs, fr)], k)


def recode_unmigrated(lists, u_coded):
    """Bring U's full-precision scores down to the scale of compressed ones.

    u_coded is the search over U's codes. The line goes through the r-th best full-precision score
    and the r-th best compressed score of the same docs, so it's dual_tail's idea once more:
    whenever two groups of docs are scored differently, fit the line on docs scored both ways.
    """
    if lists.u_old is None or lists.m_new is None:
        return lists
    s, r = lists.u_old
    return Lists((on_line(*fit_line(s, u_coded[0]), s), r), lists.m_old, lists.m_new)


def rerank(new_list, old_score, slope, weight=OLD_WEIGHT):
    """Re-order the new index's results by (1 - w) * new score + w * slope * old score.

    slope is one number for all queries: the average slope of dual_tail's lines, which are known
    by the time the migration ends. Their intercepts don't matter, because they add the same
    amount to every doc of a query.
    """
    s, r = new_list
    old = old_score(r)
    f = np.where((s > MISSING) & (old > MISSING), (1 - weight) * s + weight * slope * old, MISSING)
    order = np.argsort(-f, axis=1, kind="stable")
    return np.take_along_axis(f, order, 1), np.take_along_axis(r, order, 1)


def expected_line(stale, end, p):
    """Quality a calibrated merge should have at stage p, given the two ends."""
    return stale + p * (end - stale)
