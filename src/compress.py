"""E6: does a migration need twice the memory?

dual_tail and dual_fused want every doc's old vector until the end, which means two full sets of
vectors by the time the migration is done. But once a doc is migrated, its old vector has less to
do. It no longer ranks the doc on its own, it only helps fit the calibration line and, in
dual_fused, makes up 30% of the score. So E6 swaps it for a small code at that moment:

    unmigrated doc   old vector at full precision (plus its code)
    migrated doc     new vector, and the code of the old one

That's one full vector per doc at every stage, plus a code. compress() gives back what a FAISS
codec decodes, because scoring a full-precision query against decoded vectors is what a PQ index
does itself (the "asymmetric" distance):

    SQ8        1 byte per dimension                                4x smaller
    PQ<m>      product quantization, m pieces, 1 byte each         4d / m times smaller

PQ learns its codebooks from the vectors. On a corpus of a few thousand docs 256 centroids per
piece can almost memorize them, which makes PQ look better than it would at scale. That's why E6
runs on FiQA and Quora and not on the two small datasets.
"""

import faiss
import numpy as np


def codecs_for(dim):
    """The codecs E6 compares for vectors of this size: none, SQ8, and PQ at 16x, 32x and 64x."""
    return ["float32", "SQ8", f"PQ{dim // 4}", f"PQ{dim // 8}", f"PQ{dim // 16}"]


def train_codec(vecs, spec, train_size=100_000, seed=0):
    """A trained FAISS codec: sa_encode turns vectors into codes, sa_decode turns codes back into vectors."""
    n, d = vecs.shape
    # "np" skips polysemous training, which takes minutes and only reorders the codes
    codec = faiss.index_factory(d, spec + "np" if spec.startswith("PQ") else spec, faiss.METRIC_INNER_PRODUCT)
    if n > train_size:
        vecs = vecs[np.sort(np.random.default_rng(seed).choice(n, train_size, replace=False))]
    codec.train(np.ascontiguousarray(vecs, dtype=np.float32))
    return codec


def compress(vecs, spec):
    """Returns (decoded float32 vectors, bytes per doc). The bytes include the doc's share of the codebooks."""
    n, d = vecs.shape
    if spec == "float32":
        return vecs, 4.0 * d
    codec = train_codec(vecs, spec)
    codes = codec.sa_encode(np.ascontiguousarray(vecs, dtype=np.float32))
    shared = 256 * 4 * d if spec.startswith("PQ") else 2 * 4 * d     # codebooks, or SQ8's min and range per dimension
    return codec.sa_decode(codes).astype(np.float32), codes.shape[1] + shared / n
