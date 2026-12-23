"""RQ2, the follow-up: why does HNSW lose native docs in the mixed index?

    uv run python scripts/15_mixed_index_diagnosis.py --datasets nfcorpus      # quick try
    uv run python scripts/15_mixed_index_diagnosis.py                          # MiniLM migration
    uv run python scripts/15_mixed_index_diagnosis.py --old-model ada002      # OpenAI migration

E2 found that early in a migration the few native docs are harder to find than the translated ones,
mostly with bge. The index is the calibrated mixed index: real B vectors for migrated docs, translated
A vectors for the rest. This looks at three possible reasons, for native and translated docs separately:

    length     real B vectors have length 1. Translated ones are shifted and rescaled but not
               re-normalized, and in an inner-product graph longer vectors attract more links
    in-links   how many docs link to this one on the graph's bottom level. No links, no way in
    cut off    HNSW moves from doc to doc along links, and it only keeps the efSearch best docs it has
               seen. So take a query's exact top efSearch and look at the links among just those docs.
               Most of them form one connected part. A doc with no path to it from that part is cut
               off: to get there, the search would have to walk through docs it has no reason to keep

The docs HNSW misses should all be cut off. When a search stops, it has checked the links of every
doc on its final list. So if a doc from the exact top efSearch is linked from a doc on that list, the
search has seen it, and it's too good to be dropped. Whatever is missing has no path to it from what
was found. (Hua et al., SIGMOD 2025, prove this and use it to explain hard queries.) The open
question here is whether native docs are cut off more often than translated ones, and when.

Writes rq2_diagnosis.csv in the old model's results folder.
"""

import argparse
import time

import faiss
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

import _path  # noqa: F401
from src.config import MIGRATIONS, results_dir
from src.data import load_beir
from src.embed import get_embeddings, is_cached
from src.hnsw_migration import build_hnsw
from src.migration import migrated_ids, mixed_vectors, search
from src.orders import get_order

P_VALUES = [0.05, 0.2, 0.6]
EF_VALUES = [100, 200, 400]


def load_vectors(ds, key, kind):
    if not is_cached(ds.name, key, kind):
        raise SystemExit(f"No cached {kind} for {key} on {ds.name}.")
    return get_embeddings(ds, key, kind)[0]


def bottom_links(index):
    """(n_docs, 2M) array: the docs each doc links to on the bottom level, -1 for unused slots."""
    h, n = index.hnsw, index.ntotal
    first = faiss.vector_to_array(h.offsets).astype(np.int64)[:n]
    return faiss.vector_to_array(h.neighbors)[first[:, None] + np.arange(h.nb_neighbors(0))]


def cut_off(links, top, k=10):
    """Which of the first k docs in `top` have no path from the main part of `top`?

    top is one query's exact result list, best first. Only links between docs in the list count. The
    main part is the biggest group of docs that can all reach each other.
    """
    size = len(top)
    place = np.full(len(links), -1)
    place[top] = np.arange(size)
    to = links[top]
    source, target = np.nonzero(to >= 0)[0], place[to[to >= 0]]
    inside = target >= 0
    graph = csr_matrix((np.ones(inside.sum()), (source[inside], target[inside])), shape=(size, size))
    _, group = connected_components(graph, directed=True, connection="strong")
    start = np.flatnonzero(group == np.bincount(group).argmax())[0]
    reached = np.zeros(size, dtype=bool)
    reached[breadth_first_order(graph, start, directed=True, return_predecessors=False)] = True
    return ~reached[:k]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS))
    p.add_argument("--new-models", nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "fiqa"])
    p.add_argument("--ps", nargs="+", type=float, default=P_VALUES)
    p.add_argument("--efs", nargs="+", type=int, default=EF_VALUES)
    args = p.parse_args()

    old = args.old_model
    out = results_dir(old)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.datasets:
        ds = load_beir(name)
        a_docs = load_vectors(ds, old, "docs")
        n = len(a_docs)
        order = get_order("random", name, old, a_docs, 0)      # the order E2 used
        for new in args.new_models or MIGRATIONS[old]:
            b_docs, b_q = load_vectors(ds, new, "docs"), load_vectors(ds, new, "queries")
            for frac in args.ps:
                t0 = time.time()
                m = migrated_ids(order, frac)
                native = np.zeros(n, dtype=bool)
                native[m] = True
                vecs = mixed_vectors(a_docs, b_docs, m, np.flatnonzero(~native))[2].astype(np.float32)
                index = build_hnsw(vecs)
                links = bottom_links(index)
                top = search(vecs, b_q, max(args.efs))[1]
                hits = top[:, :10]
                length = np.linalg.norm(vecs, axis=1)
                in_links = np.bincount(links[links >= 0], minlength=n)
                for ef in args.efs:
                    index.hnsw.efSearch = ef
                    found = index.search(b_q, 10)[1]
                    missed = ~(hits[:, :, None] == found[:, None, :]).any(axis=2)
                    cut = np.array([cut_off(links, t[:ef]) for t in top])
                    for group, docs in (("native", native), ("translated", ~native)):
                        here = docs[hits]
                        rows.append({"dataset": name, "new_model": new, "p": frac, "ef_search": ef, "group": group,
                                     "length": length[docs].mean(), "in_links": np.median(in_links[docs]),
                                     "hits": int(here.sum()), "n_missed": int(missed[here].sum()),
                                     "n_cut_off": int(cut[here].sum()), "n_both": int((missed & cut)[here].sum()),
                                     "missed": missed[here].mean(), "cut_off": cut[here].mean()})
                print(f"{name} {old}->{new} p={frac}: {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(out / "rq2_diagnosis.csv", index=False)

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    keys = ["dataset", "new_model", "p"]
    wide = df[df.ef_search == min(args.efs)].pivot(index=keys, columns="group", values=["length", "in_links"])
    show = pd.DataFrame({title: [f"{a:.{digits}f} / {b:.{digits}f}" for a, b in
                                 zip(wide[col, "native"], wide[col, "translated"])]
                         for col, title, digits in (("length", "length", 2), ("in_links", "in-links", 0))},
                        index=wide.index)
    print("\nnative / translated docs in the mixed index")
    print(show.to_string())
    print("\nof exact search's top 10: share HNSW missed (share that was cut off)")
    df["cell"] = [f"{a:.3f} ({b:.3f})" for a, b in zip(df.missed, df.cut_off)]
    print(df.pivot(index=keys, columns=["ef_search", "group"], values="cell").to_string())
    for group, g in df.groupby("group"):
        print(f"\n{group} docs: HNSW missed {g.n_missed.sum():,} of {g.hits.sum():,}, and "
              f"{g.n_both.sum() / max(g.n_missed.sum(), 1):.1%} of the missed ones were cut off "
              f"({g.n_both.sum() / max(g.n_cut_off.sum(), 1):.1%} of the cut-off ones were missed)")
    print(f"Saved {out / 'rq2_diagnosis.csv'}")


if __name__ == "__main__":
    main()
