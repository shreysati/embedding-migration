"""Step 3: check the pipeline by reproducing published full-rebuild scores.

For each dataset and model with saved embeddings:
  1. exact search over all documents, scored with nDCG@10 and Recall@100
  2. compare nDCG@10 with the published number (should be within ~1.5 points)
  3. build an HNSW index and see how close it gets to exact search

Run:  python scripts/03_check_baselines.py
Writes results/baselines.csv and results/hnsw_check.csv.
"""

import pandas as pd

import _path  # noqa: F401
from src.config import CACHE_DIR, DATA_DIR, DATASETS, MODELS, PUBLISHED_NDCG10, RESULTS_DIR
from src.data import load_beir
from src.embed import get_embeddings
from src.metrics import evaluate
from src.search import ann_recall, build_hnsw, exact_search, hnsw_search, to_run

TOLERANCE = 1.5  # nDCG@10 points
EF_VALUES = [16, 32, 64, 128, 256]


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows, hnsw_rows = [], []

    for name in DATASETS:
        if not (DATA_DIR / name / "corpus.jsonl").exists():
            print(f"skip {name}: not downloaded yet")
            continue
        ds = load_beir(name)
        for model_key in MODELS:
            if not (CACHE_DIR / name / model_key / "docs.npy").exists():
                print(f"skip {model_key}/{name}: not embedded yet")
                continue
            docs, doc_ids = get_embeddings(ds, model_key, "docs")
            queries, query_ids = get_embeddings(ds, model_key, "queries")

            scores, idx = exact_search(docs, queries, k=100)
            res = evaluate(to_run(scores, idx, doc_ids, query_ids), ds.qrels)
            ours = 100 * res["ndcg@10"]
            published = PUBLISHED_NDCG10.get((model_key, name))
            if published is None:
                verdict = "no published number to compare"
            elif abs(ours - published) <= TOLERANCE:
                verdict = "OK"
            else:
                verdict = "CHECK (see README troubleshooting)"
            rows.append({
                "dataset": name, "model": model_key,
                "ndcg@10": round(ours, 2), "recall@100": round(100 * res["recall@100"], 2),
                "published_ndcg@10": published, "verdict": verdict,
            })
            print(f"{model_key:7s} {name:9s} nDCG@10={ours:5.1f}  published={published}  {verdict}")

            # HNSW against exact search on the same vectors.
            index = build_hnsw(docs)
            for ef in EF_VALUES:
                _, h_idx, ms = hnsw_search(index, queries, k=10, ef_search=ef)
                hnsw_rows.append({
                    "dataset": name, "model": model_key, "ef_search": ef,
                    "ann_recall@10": round(ann_recall(h_idx, idx, k=10), 4),
                    "ms_per_query": round(ms, 3),
                })

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "baselines.csv", index=False)
    pd.DataFrame(hnsw_rows).to_csv(RESULTS_DIR / "hnsw_check.csv", index=False)
    print(f"\nSaved {RESULTS_DIR / 'baselines.csv'} and {RESULTS_DIR / 'hnsw_check.csv'}")
    if hnsw_rows:
        print(pd.DataFrame(hnsw_rows).to_string(index=False))


if __name__ == "__main__":
    main()
