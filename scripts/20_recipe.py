"""The whole recipe, with one change: users keep the old index until 20% of the docs are done.

    uv run python scripts/20_recipe.py

E7's recipe merges the two indexes from the first migrated doc on. With popular docs first that
backfired early: on Quora and on FiQA -> bge it was below the old index at 5% and 10%. The docs that
went first were picked because the old model scores them high, so they're not a fair sample to
calibrate on, and too many of them end up in the top 10.

But nothing forces anyone to switch that early. The weight can't be chosen before 20% anyway. So:

    1. re-embed the docs past queries used first
    2. until 20% is done, keep answering from the old index
    3. at 20%, choose the old model's weight on past queries with known answers
    4. from then on, merge both indexes and score migrated docs with both models

I came up with step 2 after seeing E7's results, so it isn't a prediction that came true.

No vectors needed: this only reads the per-query scores of E7 (18_run_e7.py) and, if they're there,
of RRF with ties going its way (19_rrf_ties.py), for both migrations and Quora.

Writes results/recipe_stages.csv (every stage against the old index), results/recipe_tests.csv (area
under nDCG@10-vs-p against the other strategies) and results/recipe_summary.csv (one row per pair).
"""

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.config import MIGRATIONS, results_dir
from src.stats import bootstrap_ci, holm, randomization_test

SWITCH_AT = 0.2
PAIR = ["old_model", "new_model", "dataset"]

_trapz = getattr(np, "trapezoid", None) or np.trapz   # renamed in numpy 2.0


def read(stem):
    """One per-query file from every results folder, BEIR and Quora together. None if there's none."""
    found = []
    for old in MIGRATIONS:
        for tag in ("", "quora_"):
            path = results_dir(old) / f"{stem}_{tag}per_query.csv.gz"
            if path.exists():
                found.append(pd.read_csv(path, dtype={"query_id": str}).assign(old_model=old))
    return pd.concat(found, ignore_index=True) if found else None


def curves(e7, rrf=None):
    """{strategy: table with a row per pair and query and a column per stage}, averaged over seeds."""
    t = e7.groupby([*PAIR, "query_id", "order", "strategy", "p"])["ndcg@10"].mean().unstack("p")

    def one(order, strategy):
        return t.xs((order, strategy), level=("order", "strategy"))
    out = {"dual_tail": one("random", "dual_tail"), "recipe": one("demand", "tuned").copy()}
    old_index = out["dual_tail"][0.0]
    for p in out["recipe"].columns:
        if p < SWITCH_AT:
            out["recipe"][p] = old_index
    if rrf is not None:                             # ties go to the bigger side, RRF's best case
        best = rrf[rrf["first"] == np.where(rrf.p < 0.5, "old", "new")]
        r = best.groupby([*PAIR, "query_id", "p"])["ndcg@10"].mean().unstack("p")
        r = r.reindex(out["dual_tail"].index)
        r[0.0], r[1.0] = out["dual_tail"][0.0], out["dual_tail"][1.0]
        out["rrf"] = r[list(out["dual_tail"].columns)]
    return out


def compare(x, y):
    lo, hi = bootstrap_ci(x, y) if (x != y).any() else (0.0, 0.0)
    return {"mean_diff": (x - y).mean(), "ci_low": lo, "ci_high": hi, "p_value": randomization_test(x, y)}


def with_holm(rows):
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p_value)
    t["significant"] = t.p_holm < 0.05
    return t


def first_sustained(ps, ok):
    """Smallest p from which ok holds for every later stage too, or nan."""
    stays = np.flip(np.logical_and.accumulate(np.flip(np.asarray(ok))))
    return float(np.asarray(ps)[stays.argmax()]) if stays.any() else np.nan


def main():
    e7 = read("e7")
    if e7 is None:
        raise SystemExit("No e7_per_query.csv.gz yet. Run scripts/18_run_e7.py first.")
    c = curves(e7, read("rrf"))
    ps = list(c["recipe"].columns)
    stages, tests, summary = [], [], []
    for pair in c["recipe"].index.droplevel("query_id").unique():
        g = {name: t.loc[pair] for name, t in c.items()}
        old_index = g["dual_tail"][0.0].to_numpy()
        key = dict(zip(PAIR, pair))
        stages += [{**key, "p": p, "old_index": old_index.mean(), "recipe": g["recipe"][p].mean(),
                    **compare(g["recipe"][p].to_numpy(), old_index)} for p in ps if SWITCH_AT <= p < 1]
        area = {name: _trapz(t.to_numpy(), ps, axis=1) for name, t in g.items()}
        tests += [{**key, "against": name, **compare(area["recipe"], area[name])} for name in g if name != "recipe"]
        full = g["dual_tail"][1.0].mean()
        p_star = {f"p_star_{name}": first_sustained(ps, t.mean() >= 0.95 * full - 1e-9) for name, t in g.items()}
        summary.append({**key, "old_index": old_index.mean(), "full_rebuild": full,
                        "recipe_end": g["recipe"][1.0].mean(), **p_star})
    stages, tests, summary = with_holm(stages), with_holm(tests), pd.DataFrame(summary)
    out = results_dir()
    for t, stem in ((stages, "stages"), (tests, "tests"), (summary, "summary")):
        t.to_csv(out / f"recipe_{stem}.csv", index=False)

    def cells(t):
        return [f"{a:+.4f}{'*' if s else ' '}" for a, s in zip(t.mean_diff, t.significant)]
    pd.set_option("display.width", 200)
    print("recipe minus the old index, once it has switched (* = Holm p < 0.05)")
    print(stages.assign(cell=cells(stages)).pivot(index=PAIR, columns="p", values="cell").to_string())
    up, down = stages.mean_diff > 0, stages.mean_diff < 0
    print(f"above it at {up.sum()} of {len(stages)} stages ({(up & stages.significant).sum()} significantly), below at "
          f"{down.sum()} ({(down & stages.significant).sum()} significantly), lowest {stages.mean_diff.min():+.4f}")
    print("\narea under nDCG@10-vs-p, recipe minus the others under a random order (* = Holm p < 0.05)")
    print(tests.assign(cell=cells(tests)).pivot(index=PAIR, columns="against", values="cell").to_string())
    print("\nfrom which p each one stays at 95% of the full rebuild (0 = the old index was already that close)")
    print(summary.set_index(PAIR).round(4).to_string())
    print(f"\nSaved recipe_*.csv in {out}")


if __name__ == "__main__":
    main()
