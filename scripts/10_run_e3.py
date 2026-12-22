"""E3: does the order docs get re-embedded in change how fast quality comes back?

    uv run python scripts/10_run_e3.py --datasets scifact --seeds 1     # quick try
    uv run python scripts/10_run_e3.py                                  # MiniLM migration
    uv run python scripts/10_run_e3.py --old-model ada002              # OpenAI migration

Runs E1's stages (exact search, Procrustes adapters) under three orders from src/orders.py:
random (identical to E1), stratified and coverage-first. Each order gets 3 seeds.

For each strategy it reports p* and the area under the nDCG@10-vs-p curve (AUC, by the
trapezoid rule over the p grid; higher means quality came back sooner). Orders are then
compared query by query: each query's AUC is averaged over seeds, and stratified and
coverage are each tested against random with a paired randomization test, Holm-corrected.

Also records how well M covers the corpus at each stage, in the old model's space: the
best similarity from unmigrated docs to migrated ones, averaged and for the worst-covered
5% of docs. Farthest-first targets the worst case, not the average.

Writes e3_runs.csv, e3_summary.csv, e3_auc.csv, e3_order_tests.csv and e3_per_query.csv.gz
in the old model's results folder.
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
from src.migration import migrated_ids, run_stage
from src.orders import ORDERS, coverage_of, get_order
from src.stats import bootstrap_ci, holm, randomization_test

P_VALUES = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
MAIN = ["dual_tail", "mixed_calibrated", "query_adapter", "stale", "full_rebuild"]   # per-query scores saved


def load_vectors(ds, key):
    for kind in ("docs", "queries"):
        if not is_cached(ds.name, key, kind):
            raise SystemExit(f"No cached {kind} for {key} on {ds.name}.")
    return get_embeddings(ds, key, "docs")[0], get_embeddings(ds, key, "queries")[0]


_trapz = getattr(np, "trapezoid", None) or np.trapz   # renamed in numpy 2.0


def auc(ps, ys):
    order = np.argsort(ps)
    return float(_trapz(np.asarray(ys)[order], np.asarray(ps)[order]))


def start_at_stale(df, keys, keep_col=None):
    """Add a p = 0 row, copied from stale, for every strategy that doesn't have one."""
    if 0.0 not in set(df.p):
        return df
    stale0 = df[(df.strategy == "stale") & (df.p == 0.0)]
    extra = []
    for strat in df.strategy.unique():
        has0 = df[(df.strategy == strat) & (df.p == 0.0)]
        if len(has0):
            continue
        rows = stale0.copy()
        rows["strategy"] = strat
        if keep_col:   # keep the strategy's own adapter label
            rows[keep_col] = df.loc[df.strategy == strat, keep_col].iloc[0]
        extra.append(rows)
    return pd.concat([df] + extra, ignore_index=True) if extra else df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS))
    p.add_argument("--new-models", nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "fiqa"])
    p.add_argument("--orders", nargs="+", default=ORDERS, choices=ORDERS)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--ps", nargs="+", type=float, default=P_VALUES)
    args = p.parse_args()

    old = args.old_model
    out = results_dir(old)
    out.mkdir(parents=True, exist_ok=True)
    rows, per_query = [], []
    for name in args.datasets:
        ds = load_beir(name)
        a_docs, a_q = load_vectors(ds, old)
        for policy in args.orders:
            for seed in range(args.seeds):
                t0 = time.time()
                order = get_order(policy, name, old, a_docs, seed)
                print(f"{name} {policy} order, seed {seed}: ready in {time.time() - t0:.0f}s")
        for new in args.new_models or MIGRATIONS[old]:
            b_docs, b_q = load_vectors(ds, new)
            print(f"\n{name} {old}->{new}")
            for policy in args.orders:
                for seed in range(args.seeds):
                    order = get_order(policy, name, old, a_docs, seed)
                    line = []
                    for frac in args.ps:
                        m = migrated_ids(order, frac)
                        cov = coverage_of(a_docs, m, seed) if 0 < frac < 1 else np.nan
                        cov_worst = coverage_of(a_docs, m, seed, worst=True) if 0 < frac < 1 else np.nan
                        results = run_stage(a_docs, a_q, b_docs, b_q, ds.doc_ids, ds.query_ids, m,
                                            adapters=("procrustes",), seed=seed)
                        for (strategy, adapter), (run, info) in results.items():
                            score = evaluate(run, ds.qrels)
                            rows.append({"dataset": name, "new_model": new, "order": policy, "seed": seed,
                                         "p": frac, "strategy": strategy, "adapter": adapter or "-",
                                         "ndcg@10": score["ndcg@10"], "top10_from_m": info.get("top10_from_m"),
                                         "coverage": cov, "coverage_worst5": cov_worst})
                            if strategy in MAIN:
                                per_query += [(name, new, policy, seed, frac, strategy, q, v)
                                              for q, v in score["per_query_ndcg"].items()]
                        tail = [r["ndcg@10"] for r in rows[-len(results):] if r["strategy"] == "dual_tail"]
                        if tail and 0 < frac < 1:
                            line.append(f"{frac:g}:{tail[0]:.3f}")
                    print(f"  {policy:10} seed {seed}  dual_tail " + "  ".join(line))
                pd.DataFrame(rows).to_csv(out / "e3_runs.csv", index=False)

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "e3_runs.csv", index=False)
    pq = pd.DataFrame(per_query, columns=["dataset", "new_model", "order", "seed", "p", "strategy",
                                          "query_id", "ndcg@10"])
    pq.to_csv(out / "e3_per_query.csv.gz", index=False)

    # adapter strategies need migrated docs to train on, so they have no p = 0 row. At p = 0
    # every strategy is just the old index, so their curves start at stale's score.
    runs = start_at_stale(runs, ["dataset", "new_model", "order", "seed"], "adapter")
    pq = start_at_stale(pq, ["dataset", "new_model", "order", "seed", "query_id"])

    keys = ["dataset", "new_model", "order", "strategy", "adapter", "p"]
    summary = runs.groupby(keys)[["ndcg@10", "coverage", "coverage_worst5", "top10_from_m"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    full = summary[summary.strategy == "full_rebuild"].groupby(["dataset", "new_model"])["ndcg@10_mean"].mean()
    summary["ndcg_rel"] = summary.apply(lambda r: r["ndcg@10_mean"] / full[r.dataset, r.new_model], axis=1)
    summary.to_csv(out / "e3_summary.csv", index=False)

    # AUC and p* per order
    aucs = []
    for (d, mdl, pol, strat, ad), g in summary.groupby(["dataset", "new_model", "order", "strategy", "adapter"]):
        g = g.sort_values("p")
        ok = (g.ndcg_rel >= 0.95).to_numpy()
        stays = np.flip(np.logical_and.accumulate(np.flip(ok)))
        aucs.append({"dataset": d, "new_model": mdl, "order": pol, "strategy": strat, "adapter": ad,
                     "auc_ndcg": auc(g.p, g["ndcg@10_mean"]), "auc_rel": auc(g.p, g.ndcg_rel),
                     "p_star": g.p.to_numpy()[stays.argmax()] if stays.any() else np.nan})
    aucs = pd.DataFrame(aucs)
    aucs.to_csv(out / "e3_auc.csv", index=False)

    # orders against random, query by query: AUC per query (mean over seeds first)
    pq = pq.groupby(["dataset", "new_model", "order", "strategy", "p", "query_id"], as_index=False)["ndcg@10"].mean()
    wide_p = pq.pivot_table(index=["dataset", "new_model", "order", "strategy", "query_id"],
                            columns="p", values="ndcg@10")
    grid = np.array(sorted(wide_p.columns))
    q_auc = pd.Series(_trapz(wide_p[grid].to_numpy(), grid, axis=1), index=wide_p.index, name="auc").reset_index()
    tests = []
    for (d, mdl, strat), g in q_auc.groupby(["dataset", "new_model", "strategy"]):
        if strat in ("stale", "full_rebuild"):
            continue
        wide = g.pivot(index="query_id", columns="order", values="auc")
        for pol in [o for o in args.orders if o != "random"]:
            if pol not in wide or "random" not in wide:
                continue
            both = wide[[pol, "random"]].dropna()
            x, y = both[pol].to_numpy(), both["random"].to_numpy()
            lo, hi = bootstrap_ci(x, y)
            tests.append({"dataset": d, "new_model": mdl, "strategy": strat, "order": pol,
                          "auc_diff_vs_random": (x - y).mean(), "ci_low": lo, "ci_high": hi,
                          "p_value": randomization_test(x, y)})
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm"] = holm(tests.p_value)
        tests["significant"] = tests.p_holm < 0.05
    tests.to_csv(out / "e3_order_tests.csv", index=False)

    pd.set_option("display.width", 160)
    for strat in ("dual_tail", "mixed_calibrated", "query_adapter"):
        sub = aucs[(aucs.strategy == strat)]
        if sub.empty:
            continue
        print(f"\n{strat}: area under nDCG@10-vs-p (relative to full rebuild; p* in brackets)")
        cell = sub.apply(lambda r: f"{r.auc_rel:.3f} ({r.p_star:g})", axis=1)
        print(sub.assign(cell=cell).pivot(index=["dataset", "new_model"], columns="order", values="cell").to_string())
        t = tests[tests.strategy == strat] if len(tests) else tests
        if len(t):
            cell = t.apply(lambda r: f"{r.auc_diff_vs_random:+.4f}{'*' if r.significant else ' '}", axis=1)
            print(f"{strat}: per-query AUC minus random order (* = Holm p < 0.05)")
            print(t.assign(cell=cell).pivot(index=["dataset", "new_model"], columns="order", values="cell").to_string())
    cov = summary[(summary.strategy == "stale") & (summary.p.isin([0.05, 0.2, 0.4]))]
    print("\ncoverage: best similarity from unmigrated to migrated docs (old model space), average")
    print(cov.pivot_table(index=["dataset", "order"], columns="p", values="coverage_mean").round(3).to_string())
    print("and for the worst-covered 5% of docs:")
    print(cov.pivot_table(index=["dataset", "order"], columns="p", values="coverage_worst5_mean").round(3).to_string())
    print(f"\nSaved e3_*.csv in {out}")


if __name__ == "__main__":
    main()
