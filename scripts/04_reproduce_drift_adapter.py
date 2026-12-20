"""Reproduces Drift-Adapter (Vejendla 2025) on AG News, MiniLM -> MPNet.

    uv run python scripts/04_reproduce_drift_adapter.py --n-db 20000 --n-queries 2000   # quick try
    uv run python scripts/04_reproduce_drift_adapter.py                                 # full run

Embeds AG News with both models (cached and resumable like 02_embed.py), trains the
three adapters on 20,000 pairs with 5 seeds, and compares against the paper's Table 1.
Writes results/e0_runs.csv (every seed) and results/e0_summary.csv (mean and std).
"""

import argparse

import pandas as pd

import _path  # noqa: F401
from src.agnews import load_agnews
from src.config import RESULTS_DIR
from src.e0 import PAPER_AGNEWS, run_e0
from src.embed import get_embeddings, is_cached, load_model, pick_device

OLD, NEW = "minilm", "mpnet"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-db", type=int, default=None, help="sample this many train articles (default: all 120,000)")
    p.add_argument("--n-queries", type=int, default=None, help="sample this many test articles (default: all 7,600)")
    p.add_argument("--pairs", type=int, default=20000)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--adapters", nargs="+", default=["procrustes", "lowrank", "mlp"])
    p.add_argument("--ef-search", type=int, default=50)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="for embedding")
    p.add_argument("--attn", choices=["sdpa", "eager"], default=None)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    ds = load_agnews(args.n_db, args.n_queries)
    print(f"{ds.name}: {len(ds.doc_ids)} database articles, {len(ds.query_ids)} queries")

    device = pick_device() if args.device == "auto" else args.device
    vecs = {}
    for key in (OLD, NEW):
        # only load the model if something still needs embedding
        need = not all(is_cached(ds.name, key, kind) for kind in ("docs", "queries"))
        model = load_model(key, device=device, attn=args.attn) if need else None
        for kind in ("docs", "queries"):
            vecs[key, kind], _ = get_embeddings(ds, key, kind, model=model, batch_size=args.batch_size)
            print(f"{key:7s} {kind:8s} {vecs[key, kind].shape}")

    rows = run_e0(
        vecs[OLD, "docs"], vecs[OLD, "queries"], vecs[NEW, "docs"], vecs[NEW, "queries"],
        adapters=args.adapters, n_pairs=args.pairs, seeds=range(args.seeds), ef_search=args.ef_search,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS_DIR / "e0_runs.csv", index=False)

    cols = ["r10_arr", "mrr_arr", "cos_to_old_query", "recall@10_old_truth", "latency_us", "batch_latency_us"]
    summary = runs.groupby("method", sort=False)[cols].agg(["mean", "std"]).round(4)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    for kind, paper in PAPER_AGNEWS.items():
        if kind in summary.index:
            summary.loc[kind, "paper_r10_arr"] = paper["r10_arr"]
            summary.loc[kind, "paper_mrr_arr"] = paper["mrr_arr"]
            summary.loc[kind, "paper_latency_us"] = paper["latency_us"]
    summary.to_csv(RESULTS_DIR / "e0_summary.csv")
    print("\n" + summary.to_string())
    print(f"\nSaved {RESULTS_DIR / 'e0_runs.csv'} and {RESULTS_DIR / 'e0_summary.csv'}")


if __name__ == "__main__":
    main()
