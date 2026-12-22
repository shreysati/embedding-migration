"""E4: where the calibration sample comes from. Keep one, buy one, or do without.

    uv run python scripts/11_run_e4.py --datasets scifact --seeds 1     # quick try
    uv run python scripts/11_run_e4.py                                  # MiniLM migration
    uv run python scripts/11_run_e4.py --old-model ada002              # OpenAI migration

Runs the strategies in src/calibration.py (exact search, no adapters) under three orders:
random, coverage-first and clusters (whole k-means clusters one after another). 3 seeds
each, and the reference set R is redrawn for each seed.

For each strategy and order it reports:
  vs_line     area under the nDCG@10-vs-p curve minus the area under the straight line
              from stale (p = 0) to the full rebuild (p = 1). Positive means quality came
              back faster than "proportional to how much is migrated".
  share gap   top10_from_m minus the full rebuild's top10_from_m at the same stage. A well
              calibrated merge puts as many migrated docs in the top 10 as the rebuild
              would, whatever the order, so this should stay near 0.
  tests       each strategy's per-query AUC against dual_tail's (mean over seeds first),
              paired randomization test, Holm-corrected within each old model.

With the random order, dual_tail's rows should match E3's exactly; the script checks
that if e3_runs.csv is there.

Writes e4_runs.csv, e4_summary.csv, e4_auc.csv, e4_tests.csv and e4_per_query.csv.gz in
the old model's results folder.
"""

import argparse
import time

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.calibration import E4_STRATEGIES, reference_rows, run_stage_e4
from src.config import MIGRATIONS, results_dir
from src.data import load_beir
from src.embed import get_embeddings, is_cached
from src.metrics import evaluate
from src.migration import migrated_ids
from src.orders import ALL_ORDERS, get_order
from src.stats import bootstrap_ci, holm, randomization_test

P_VALUES = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
DEFAULT_ORDERS = ["random", "coverage", "clusters"]
NO_TEST = ("stale", "full_rebuild", "dual_tail")   # dual_tail is what the others are tested against

_trapz = getattr(np, "trapezoid", None) or np.trapz   # renamed in numpy 2.0


def load_vectors(ds, key):
    for kind in ("docs", "queries"):
        if not is_cached(ds.name, key, kind):
            raise SystemExit(f"No cached {kind} for {key} on {ds.name}.")
    return get_embeddings(ds, key, "docs")[0], get_embeddings(ds, key, "queries")[0]


def auc(ps, ys):
    order = np.argsort(ps)
    return float(_trapz(np.asarray(ys)[order], np.asarray(ps)[order]))


def check_against_e3(runs, out):
    """dual_tail with the random order is computed exactly as in E3, so the numbers should agree."""
    path = out / "e3_runs.csv"
    if not path.exists():
        return
    e3 = pd.read_csv(path)
    keys = ["dataset", "new_model", "order", "seed", "p"]
    a = runs[(runs.strategy == "dual_tail") & (runs.order == "random")][keys + ["ndcg@10"]]
    b = e3[(e3.strategy == "dual_tail") & (e3.order == "random")][keys + ["ndcg@10"]]
    both = a.merge(b, on=keys, suffixes=("_e4", "_e3"))
    if len(both):
        diff = (both["ndcg@10_e4"] - both["ndcg@10_e3"]).abs().max()
        print(f"\ncheck: dual_tail, random order, E4 vs E3 on {len(both)} rows: max difference {diff:.2g}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS))
    p.add_argument("--new-models", nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "fiqa"])
    p.add_argument("--orders", nargs="+", default=DEFAULT_ORDERS, choices=ALL_ORDERS)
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
        for policy in args.orders:   # orders only need the old vectors; cached after the first time
            for seed in range(args.seeds):
                t0 = time.time()
                get_order(policy, name, old, a_docs, seed)
                print(f"{name} {policy} order, seed {seed}: ready in {time.time() - t0:.0f}s")
        for new in args.new_models or MIGRATIONS[old]:
            b_docs, b_q = load_vectors(ds, new)
            print(f"\n{name} {old}->{new} (R = {len(reference_rows(len(a_docs)))} docs)")
            for policy in args.orders:
                for seed in range(args.seeds):
                    order = get_order(policy, name, old, a_docs, seed)
                    ref = reference_rows(len(a_docs), seed)
                    line = {s: [] for s in ("dual_tail", "dual_refz", "dual_tail_unpaired")}
                    for frac in args.ps:
                        m = migrated_ids(order, frac)
                        results = run_stage_e4(a_docs, a_q, b_docs, b_q, ds.doc_ids, ds.query_ids, m, ref, seed=seed)
                        rebuild_share = results["full_rebuild"][1]["top10_from_m"]
                        for strategy, (run, info) in results.items():
                            score = evaluate(run, ds.qrels)
                            rows.append({"dataset": name, "new_model": new, "order": policy, "seed": seed,
                                         "p": frac, "strategy": strategy, "ndcg@10": score["ndcg@10"],
                                         "recall@100": score["recall@100"],
                                         "top10_from_m": info["top10_from_m"], "rebuild_share": rebuild_share,
                                         "share_gap": info["top10_from_m"] - rebuild_share})
                            if strategy not in ("stale", "full_rebuild"):
                                per_query += [(name, new, policy, seed, frac, strategy, q, v)
                                              for q, v in score["per_query_ndcg"].items()]
                            if strategy in line and 0 < frac < 1:
                                line[strategy].append(f"{frac:g}:{score['ndcg@10']:.3f}")
                    for strategy, cells in line.items():
                        print(f"  {policy:9} seed {seed}  {strategy:18} " + "  ".join(cells))
                pd.DataFrame(rows).to_csv(out / "e4_runs.csv", index=False)   # save as we go

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "e4_runs.csv", index=False)
    pq = pd.DataFrame(per_query, columns=["dataset", "new_model", "order", "seed", "p", "strategy",
                                          "query_id", "ndcg@10"])
    pq.to_csv(out / "e4_per_query.csv.gz", index=False)
    check_against_e3(runs, out)

    keys = ["dataset", "new_model", "order", "strategy", "p"]
    summary = runs.groupby(keys)[["ndcg@10", "top10_from_m", "share_gap"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out / "e4_summary.csv", index=False)

    # area under each curve, against the straight line from stale to the full rebuild
    aucs = []
    for (d, mdl), g in summary.groupby(["dataset", "new_model"]):
        stale = g[g.strategy == "stale"]["ndcg@10_mean"].mean()
        full = g[g.strategy == "full_rebuild"]["ndcg@10_mean"].mean()
        for (pol, strat), h in g.groupby(["order", "strategy"]):
            h = h.sort_values("p")
            mid = h[(h.p > 0) & (h.p < 1)]
            aucs.append({"dataset": d, "new_model": mdl, "order": pol, "strategy": strat,
                         "auc": auc(h.p, h["ndcg@10_mean"]),
                         "vs_line": auc(h.p, h["ndcg@10_mean"]) - auc(h.p, stale + h.p * (full - stale)),
                         "mean_abs_share_gap": mid["share_gap_mean"].abs().mean(),
                         "max_abs_share_gap": mid["share_gap_mean"].abs().max()})
    aucs = pd.DataFrame(aucs)
    aucs.to_csv(out / "e4_auc.csv", index=False)

    # each strategy against dual_tail, query by query: per-query AUC over p (mean over seeds first)
    pq = pq.groupby(["dataset", "new_model", "order", "strategy", "p", "query_id"], as_index=False)["ndcg@10"].mean()
    wide_p = pq.pivot_table(index=["dataset", "new_model", "order", "strategy", "query_id"],
                            columns="p", values="ndcg@10")
    grid = np.array(sorted(wide_p.columns))
    q_auc = pd.Series(_trapz(wide_p[grid].to_numpy(), grid, axis=1), index=wide_p.index, name="auc").reset_index()
    tests = []
    for (d, mdl, pol), g in q_auc.groupby(["dataset", "new_model", "order"]):
        wide = g.pivot(index="query_id", columns="strategy", values="auc")
        if "dual_tail" not in wide:
            continue
        for strat in [s for s in wide.columns if s not in NO_TEST]:
            both = wide[[strat, "dual_tail"]].dropna()
            x, y = both[strat].to_numpy(), both["dual_tail"].to_numpy()
            lo, hi = bootstrap_ci(x, y)
            tests.append({"dataset": d, "new_model": mdl, "order": pol, "strategy": strat,
                          "auc_diff_vs_dual_tail": (x - y).mean(), "ci_low": lo, "ci_high": hi,
                          "p_value": randomization_test(x, y)})
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm"] = holm(tests.p_value)
        tests["significant"] = tests.p_holm < 0.05
    tests.to_csv(out / "e4_tests.csv", index=False)

    pd.set_option("display.width", 200)
    shown = [s for s in E4_STRATEGIES if s not in ("stale", "full_rebuild")]
    for pol in args.orders:
        sub = aucs[(aucs.order == pol) & aucs.strategy.isin(shown)]
        print(f"\n{pol} order: area under nDCG@10-vs-p minus the stale-to-rebuild line (higher is better)")
        print(sub.pivot(index=["dataset", "new_model"], columns="strategy", values="vs_line")[shown]
              .round(4).to_string())
    print("\nshare gap: mean |top10_from_m - rebuild's| over 0 < p < 1, averaged over datasets and models")
    print(aucs[aucs.strategy.isin(shown)].pivot_table(index="order", columns="strategy",
                                                       values="mean_abs_share_gap")[shown].round(3).to_string())
    if len(tests):
        t = tests.assign(cell=tests.apply(
            lambda r: f"{r.auc_diff_vs_dual_tail:+.4f}{'*' if r.significant else ' '}", axis=1))
        print("\nper-query AUC minus dual_tail's (* = Holm p < 0.05)")
        for pol in args.orders:
            print(f"{pol}:")
            print(t[t.order == pol].pivot(index=["dataset", "new_model"], columns="strategy", values="cell")
                  .to_string())
    print(f"\nSaved e4_*.csv in {out}")


if __name__ == "__main__":
    main()
