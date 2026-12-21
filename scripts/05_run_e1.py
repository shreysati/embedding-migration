"""E1: retrieval quality at each stage of a migration, for all five serving strategies.

    uv run python scripts/05_run_e1.py --datasets scifact --seeds 1     # quick try
    uv run python scripts/05_run_e1.py                                  # everything

Uses the embeddings cached by 02_embed.py (nothing new gets embedded). For each
dataset, each new model (mpnet, bge) and each seed, it picks a random migration
order and evaluates every strategy (see src/migration.py) at p = 0, 5, 10, 20, 40, 60, 80
and 100% migrated.

Each stage line also shows how much of the mixed index's top 10 comes from migrated
docs. With no bias toward real B vectors that share should be close to p.

Writes:
    results/e1_runs.csv      one row per dataset / model / seed / p / strategy / adapter
    results/e1_summary.csv   mean and std over seeds, plus quality relative to full rebuild
    results/e1_pstar.csv     p*: the smallest p from which a strategy stays at 95% of full rebuild
    results/e1_per_query.csv.gz  per-query nDCG@10 for the main strategies (for 07_significance.py)
"""

import argparse
import time

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.config import MIGRATIONS, results_dir
from src.data import load_beir
from src.embed import get_embeddings, is_cached
from src.metrics import evaluate
from src.migration import migrated_ids, neighbour_agreement, run_stage

P_VALUES = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]


def load_vectors(ds, key):
    for kind in ("docs", "queries"):
        if not is_cached(ds.name, key, kind):
            raise SystemExit(f"No cached {kind} for {key} on {ds.name}. Run 02_embed.py first.")
    docs, _ = get_embeddings(ds, key, "docs")
    queries, _ = get_embeddings(ds, key, "queries")
    return docs, queries


# strategies whose per-query scores get saved for 07_significance.py
PER_QUERY = ["stale", "full_rebuild", "dual_rrf", "dual_calibrated", "dual_tail", "mixed_calibrated", "query_adapter"]


def save_per_query(per_query, out):
    cols = ["dataset", "new_model", "seed", "p", "strategy", "query_id", "ndcg@10"]
    pd.DataFrame(per_query, columns=cols).to_csv(out / "e1_per_query.csv.gz", index=False)


def summarize(runs):
    keys = ["dataset", "new_model", "strategy", "adapter", "p"]
    runs = runs.assign(adapter=runs["adapter"].fillna("-"))
    cols = ["ndcg@10", "recall@100", "ms_per_query", "index_mb", "agreement_est", "top10_from_m"]
    summary = runs.groupby(keys)[cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()

    # quality as a share of the full rebuild for the same dataset and model
    full = summary[summary.strategy == "full_rebuild"].groupby(["dataset", "new_model"])["ndcg@10_mean"].mean()
    summary["ndcg_rel"] = summary.apply(lambda r: r["ndcg@10_mean"] / full[r.dataset, r.new_model], axis=1)

    # p*: the smallest p from which the strategy stays at or above 95% for the rest of the
    # migration. A strategy that hits 95% at p = 0 and then drops doesn't count as p* = 0.
    pstar = []
    for (d, mdl, strat, ad), g in summary.groupby(["dataset", "new_model", "strategy", "adapter"]):
        g = g.sort_values("p")
        ok = (g.ndcg_rel >= 0.95).to_numpy()
        stays = np.flip(np.logical_and.accumulate(np.flip(ok)))   # True where this and all later p pass
        pstar.append({"dataset": d, "new_model": mdl, "strategy": strat, "adapter": ad,
                      "p_star": g.p.to_numpy()[stays.argmax()] if stays.any() else np.nan,
                      "ndcg_rel_at_p0.2": g.loc[g.p == 0.2, "ndcg_rel"].mean()})
    return summary, pd.DataFrame(pstar)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "fiqa"])
    p.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS),
                   help="minilm (local models) or ada002 (OpenAI models, see 09_embed_api.py)")
    p.add_argument("--new-models", nargs="+", default=None, help="default: the old model's usual pair")
    p.add_argument("--adapters", nargs="+", default=["procrustes", "lowrank", "mlp"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--ps", nargs="+", type=float, default=P_VALUES)
    args = p.parse_args()

    old = args.old_model
    new_models = args.new_models or MIGRATIONS[old]
    out = results_dir(old)
    out.mkdir(parents=True, exist_ok=True)
    rows, per_query = [], []
    for name in args.datasets:
        ds = load_beir(name)
        a_docs, a_q = load_vectors(ds, old)
        for new in new_models:
            b_docs, b_q = load_vectors(ds, new)
            agreement_full = neighbour_agreement(a_docs, a_q, b_docs, b_q)
            print(f"\n{name} {old}->{new}: models agree on {agreement_full:.3f} of each query's top 10")
            for seed in range(args.seeds):
                order = np.random.default_rng(seed).permutation(len(ds.doc_ids))
                for frac in args.ps:
                    t0 = time.time()
                    m = migrated_ids(order, frac)
                    # what an operator could measure mid-migration: agreement using migrated docs only
                    est = neighbour_agreement(a_docs[m], a_q, b_docs[m], b_q) if len(m) >= 10 else np.nan
                    results = run_stage(a_docs, a_q, b_docs, b_q, ds.doc_ids, ds.query_ids, m,
                                        adapters=args.adapters, seed=seed)
                    stage = {}
                    for (strategy, adapter), (run, info) in results.items():
                        score = evaluate(run, ds.qrels)
                        stage[strategy, adapter] = score["ndcg@10"]
                        # per-query scores for the significance tests (first adapter only, to keep the file small)
                        if strategy in PER_QUERY and adapter in (None, args.adapters[0]):
                            per_query += [(name, new, seed, frac, strategy, q, v)
                                          for q, v in score["per_query_ndcg"].items()]
                        rows.append({
                            "dataset": name, "new_model": new, "seed": seed, "p": frac,
                            "migrated_docs": len(m), "strategy": strategy, "adapter": adapter,
                            "ndcg@10": score["ndcg@10"], "recall@100": score["recall@100"],
                            "agreement_est": est, "agreement_full": agreement_full, **info,
                        })
                    first = args.adapters[0]
                    # the rest (query_adapter, rrf_all_a, dual_sized, mixed_centered, other adapters) are in the CSV
                    shown = [("stale", None, "stale"), ("dual_rrf", None, "rrf"), ("dual_calibrated", None, "dual_cal"),
                             ("dual_tail", None, "dual_tail"), ("mixed", first, "mixed"),
                             ("mixed_calibrated", first, "mixed_cal"), ("full_rebuild", None, "full")]
                    line = " ".join(f"{lab}={stage[s, a]:.3f}" for s, a, lab in shown if (s, a) in stage)
                    share = [(lab, results[s, a][1]["top10_from_m"]) for s, a, lab in shown
                             if s in ("dual_calibrated", "dual_tail", "mixed_calibrated") and (s, a) in stage]
                    if 0 < frac < 1:
                        line += "  | top10 from M: " + " ".join(f"{lab} {v:.2f}" for lab, v in share)
                    print(f"  seed {seed}  p={frac:<4}  {line}  ({time.time() - t0:.0f}s)")
                # save as we go, so a crash doesn't lose finished datasets
                pd.DataFrame(rows).to_csv(out / "e1_runs.csv", index=False)
                save_per_query(per_query, out)

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "e1_runs.csv", index=False)
    summary, pstar = summarize(runs)
    summary.to_csv(out / "e1_summary.csv", index=False)
    pstar.to_csv(out / "e1_pstar.csv", index=False)
    print("\np* (smallest migrated fraction from which a strategy stays at 95%+ of full-rebuild nDCG@10):")
    table = pstar.set_index(["strategy", "adapter", "dataset", "new_model"])["p_star"].unstack(["dataset", "new_model"])
    print(table.to_string())
    print(f"\nSaved e1_runs.csv, e1_summary.csv and e1_pstar.csv in {out}")


if __name__ == "__main__":
    main()
