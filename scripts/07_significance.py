"""Is dual_tail really better than the alternatives, or is it noise?

    uv run python scripts/07_significance.py

Reads results/e1_per_query.csv.gz (written by 05_run_e1.py). For every dataset, new
model and stage 0 < p < 1, it compares dual_tail with each other strategy, query by
query. Each query's nDCG@10 is first averaged over the seeds (the migration orders),
so the test is over queries, which is where the uncertainty is.

For each comparison it reports the mean difference, a 95% bootstrap interval, and a
paired randomization test p-value, Holm-corrected across every comparison in the table.
Against stale it also checks non-inferiority: is the interval's lower end above
-MARGIN? That is the "never meaningfully worse than doing nothing" claim.

Writes results/e1_significance.csv.
"""

import pandas as pd

import _path  # noqa: F401
from src.config import MIGRATIONS, results_dir
from src.stats import bootstrap_ci, holm, randomization_test

OURS = "dual_tail"
BASELINES = ["stale", "dual_rrf", "dual_calibrated", "mixed_calibrated", "query_adapter"]
MARGIN = 0.005   # nDCG@10 points we'd call "no worse", set before looking at the tests


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS))
    out = results_dir(ap.parse_args().old_model)
    # read ids as text: FiQA's look like numbers, and mixed types would stop queries matching up
    pq = pd.read_csv(out / "e1_per_query.csv.gz", dtype={"query_id": str, "doc_id": str})
    pq = pq[(pq.p > 0) & (pq.p < 1)]
    # average over seeds first; adapter is "-" for strategies without one
    pq = pq.groupby(["dataset", "new_model", "p", "strategy", "query_id"], as_index=False)["ndcg@10"].mean()

    rows = []
    for (ds, model, p), g in pq.groupby(["dataset", "new_model", "p"]):
        wide = g.pivot(index="query_id", columns="strategy", values="ndcg@10")
        for base in BASELINES:
            if base not in wide or OURS not in wide:
                continue
            both = wide[[OURS, base]].dropna()
            x, y = both[OURS].to_numpy(), both[base].to_numpy()
            lo, hi = bootstrap_ci(x, y)
            rows.append({"dataset": ds, "new_model": model, "p": p, "baseline": base, "n_queries": len(both),
                         "mean_diff": (x - y).mean(), "ci_low": lo, "ci_high": hi,
                         "p_value": randomization_test(x, y)})

    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res.p_value)
    res["significant"] = res.p_holm < 0.05
    res["non_inferior"] = res.ci_low > -MARGIN
    res.to_csv(out / "e1_significance.csv", index=False)

    pd.set_option("display.width", 160)
    for base in BASELINES:
        sub = res[res.baseline == base]
        if sub.empty:
            continue
        print(f"\n{OURS} minus {base} (nDCG@10, mean over queries; * = Holm p < 0.05)")
        cell = sub.apply(lambda r: f"{r.mean_diff:+.3f}{'*' if r.significant else ' '}", axis=1)
        table = sub.assign(cell=cell).pivot(index=["dataset", "new_model"], columns="p", values="cell")
        print(table.to_string())
        if base == "stale":
            worse = sub[~sub.non_inferior]
            print(f"non-inferior to stale (95% CI above -{MARGIN}) at {len(sub) - len(worse)} of {len(sub)} stages")
            if len(worse):
                print(worse[["dataset", "new_model", "p", "mean_diff", "ci_low"]].to_string(index=False))
    counts = res.groupby("dataset").n_queries.agg(["min", "max"])
    print("\nqueries per comparison:", ", ".join(f"{d} {r['min']}-{r['max']}" for d, r in counts.iterrows()))
    print(f"Saved {out / 'e1_significance.csv'}")


if __name__ == "__main__":
    main()
