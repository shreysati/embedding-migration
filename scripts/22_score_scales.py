"""How far apart are two models' scores? This is where the example on the paper's first page comes from.

For each dataset and model:
- top_doc: what a query's top document scores (median over the queries)
- top_relevant: the same for its best document among the relevant ones
- random_doc: what any document scores (mean over all pairs of a query and a document)
- above_0.3 and so on: the share of the corpus that scores higher than that

    uv run python scripts/22_score_scales.py

Takes a few seconds per model, from the cached vectors, and saves results/score_scales.csv.
"""

import argparse

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.config import DATASETS, MODELS, RESULTS_DIR
from src.data import load_beir
from src.embed import get_embeddings, is_cached

CUTS = [0.3, 0.4, 0.5, 0.6]
CHUNK = 64      # queries at a time, so the scores fit in memory


def describe(docs, queries, relevant):
    """relevant: for every query, the row numbers of the documents that answer it."""
    top, best, mean, above = [], [], [], []
    for start in range(0, len(queries), CHUNK):
        scores = queries[start:start + CHUNK] @ docs.T
        top.append(scores.max(axis=1))
        best += [row[rel].max() for row, rel in zip(scores, relevant[start:start + CHUNK]) if len(rel)]
        mean.append(scores.mean(axis=1, dtype=np.float64))
        above.append(np.stack([(scores > c).mean(axis=1) for c in CUTS], axis=1))
    shares = np.concatenate(above).mean(axis=0)
    return {"top_doc": np.median(np.concatenate(top)), "top_relevant": np.median(best),
            "random_doc": np.concatenate(mean).mean(),
            **{f"above_{c}": s for c, s in zip(CUTS, shares)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    args = ap.parse_args()

    rows = []
    for name in args.datasets:
        ds = load_beir(name)
        row_of = {d: i for i, d in enumerate(ds.doc_ids)}
        relevant = [[row_of[d] for d, label in ds.qrels[q].items() if label > 0 and d in row_of] for q in ds.query_ids]
        for key in MODELS:
            if not is_cached(name, key, "docs"):
                print(f"skip {key}/{name}: not embedded yet")
                continue
            docs, queries = (get_embeddings(ds, key, kind)[0] for kind in ("docs", "queries"))
            rows.append({"dataset": name, "model": key, **describe(docs, queries, relevant)})

    if not rows:
        raise SystemExit("No vectors in the cache, run 02_embed.py first.")
    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "score_scales.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
