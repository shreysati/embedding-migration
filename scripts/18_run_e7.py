"""E7: the pieces together, with the old model's weight chosen instead of fixed.

    uv run python scripts/18_run_e7.py                          # MiniLM migration
    uv run python scripts/18_run_e7.py --old-model ada002      # OpenAI migration
    uv run python scripts/18_run_e7.py --datasets quora --new-models bge --max-queries 2000 --seeds 1 --tag quora
    uv run python scripts/18_run_e7.py --tune-only              # just the last table, takes a few minutes

E5 gave the old model 30% of the score everywhere. That helped when the two models were close and
hurt when the new one was much better. So here the weight is picked on past queries with known
answers (the datasets' train and dev queries and labels, never the test ones):

    1. re-embed the docs past queries used first (E5's demand order)
    2. until 20% is done, merge the two indexes with dual_tail
    3. at 20%, take the past queries with an answer among the migrated docs, rank only the migrated
       docs, and keep the weight with the best nDCG@10 (0, 0.1, ... 1)
    4. from then on use dual_fused with that weight

Step 3 only needs docs that have both vectors, so it works in the middle of a migration. A weight of
0 is dual_tail, so when the old model has nothing to add nothing should be lost.

The past queries need the new model's vectors too:

    uv run python scripts/02_embed.py --kinds log --models mpnet bge
    uv run python scripts/09_embed_api.py --kinds log --models te3small te3large --go

What it reports:
  chosen     the weight picked per pair, next to the one that would have been best on the test set
  ends       everything re-embedded: tuned weight against the full rebuild, query by query
  curves     the whole recipe against dual_tail and RRF under a random order: p* (from where it stays
             at 95% of the full rebuild) and the area under nDCG@10-vs-p
  tune_size  how many labelled queries are enough: 1,000 random draws of 25 to 800 of them, for two
             ways of picking: "best" takes the weight that did best on them (steps 1 to 4 use this
             one), "cautious" the smallest weight that isn't clearly worse than that

Writes e7_chosen.csv, e7_runs.csv, e7_ends.csv, e7_tests.csv, e7_tune_size.csv, e7_per_query.csv.gz
and e7_weight_scores.csv.gz, which has every query's score at every weight, so another way of picking
can be tried without running this again (with --tag quora: e7_quora_...).
"""

import argparse

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.config import MIGRATIONS, results_dir
from src.data import load_beir, load_log_labels
from src.embed import get_embeddings, is_cached
from src.fusion import Lists, fused, pair_scores, rrf, search_lists, tail
from src.metrics import evaluate
from src.migration import migrated_ids, search, to_run
from src.orders import demand_order, get_order
from src.stats import bootstrap_ci, holm, randomization_test

P_VALUES = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
TUNE_AT = 0.2
WEIGHTS = [round(0.1 * i, 1) for i in range(11)]
TUNE_SIZES = [25, 50, 100, 200, 400, 800]
DRAWS = 1000
K = 100

_trapz = getattr(np, "trapezoid", None) or np.trapz   # renamed in numpy 2.0


def load_vectors(ds, key, kind):
    if not is_cached(ds.name, key, kind):
        how = "09_embed_api.py --go" if key in ("ada002", "te3small", "te3large") else "02_embed.py"
        raise SystemExit(f"No cached {kind} for {key} on {ds.name}. Run scripts/{how} --kinds {kind} --models {key}.")
    return get_embeddings(ds, key, kind)[0]


def ndcg_by_weight(a_docs, a_q, b_docs, b_q, rows, doc_ids, qids, qrels):
    """nDCG@10 of every query (rows) at every weight (columns), ranking only the docs in `rows`."""
    def one(docs, q):
        s, i = search(docs[rows], q, K)
        return s, rows[i]
    lists = Lists(None, one(a_docs, a_q), one(b_docs, b_q))
    out = np.empty((len(qids), len(WEIGHTS)))
    for j, w in enumerate(WEIGHTS):
        res = fused(lists, lambda r: pair_scores(a_docs, a_q, r), lambda r: pair_scores(b_docs, b_q, r), w)
        score = evaluate(to_run(*res, doc_ids, qids), qrels)["per_query_ndcg"]
        out[:, j] = [score[q] for q in qids]
    return out


def answers_in(qrels, qids, docs):
    """Keep the labels that point to one of `docs`, and the queries that still have one."""
    left = {q: {d: s for d, s in qrels[q].items() if d in docs} for q in qids if q in qrels}
    return {q: r for q, r in left.items() if r}


def best_weight(scores):
    """Column with the highest mean nDCG@10. Ties go to the smaller weight."""
    return int(scores.mean(axis=0).argmax())


def cautious_weight(scores):
    """The smallest weight that's within one standard error of the best one.

    That's the one-standard-error rule from cross-validation, on the paired differences. With few
    queries it often says 0, the new model alone, which can't lose anything.
    """
    best = best_weight(scores)
    for j in range(best):
        d = scores[:, best] - scores[:, j]
        if d.mean() <= d.std(ddof=1) / np.sqrt(len(d)):
            return j
    return best


RULES = {"best": best_weight, "cautious": cautious_weight}


def draw_sizes(scores, test):
    """What each rule loses or gains on the test set when it only sees some of the labelled queries."""
    rng, by_weight = np.random.default_rng(0), test.mean(axis=0) - test[:, 0].mean()
    rows = []
    for size in [s for s in TUNE_SIZES if s < len(scores)] + [len(scores)]:
        some = [scores[rng.choice(len(scores), size, replace=False)] for _ in range(DRAWS if size < len(scores) else 1)]
        for rule, pick in RULES.items():
            js = np.array([pick(s) for s in some])
            gain = by_weight[js]
            rows.append({"n_labelled": size, "all": size == len(scores), "rule": rule,
                         "mean_weight": np.mean([WEIGHTS[j] for j in js]), "mean_change": gain.mean(),
                         "worst_change": gain.min(), "share_worse": (gain < -0.005).mean()})
    return rows


def print_sizes(sizes):
    print("\nhow many labelled past queries? change from the full rebuild (share of draws that lose over 0.005)")
    cell = [f"{a:+.4f} ({b:.0%})" for a, b in zip(sizes.mean_change, sizes.share_worse)]
    size = ["all" if a else str(b) for a, b in zip(sizes["all"], sizes.n_labelled)]
    t = sizes.assign(cell=cell, size=size)
    for rule in RULES:
        wide = t[t.rule == rule].pivot(index=["dataset", "new_model"], columns="size", values="cell")
        print(f"\n{rule} weight")
        print(wide[[c for c in [*map(str, TUNE_SIZES), "all"] if c in wide]].to_string(na_rep=""))


def first_sustained(ps, ok):
    """Smallest p from which ok holds for every later stage too, or nan."""
    stays = np.flip(np.logical_and.accumulate(np.flip(np.asarray(ok))))
    return float(np.asarray(ps)[stays.argmax()]) if stays.any() else np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS))
    p.add_argument("--new-models", nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "fiqa"])
    p.add_argument("--seeds", type=int, default=3, help="random orders to average; the demand order needs one")
    p.add_argument("--ps", nargs="+", type=float, default=P_VALUES)
    p.add_argument("--max-queries", type=int, default=0, help="use a fixed random sample of the test queries")
    p.add_argument("--tag", default="", help="put this in the file names, so other results aren't overwritten")
    p.add_argument("--tune-only", action="store_true", help="only redo the last table, how many labels are enough")
    args = p.parse_args()

    old, name_ = args.old_model, f"e7_{args.tag}_" if args.tag else "e7_"
    out = results_dir(old)
    out.mkdir(parents=True, exist_ok=True)
    ps = sorted(set(args.ps) | {0.0, 1.0})
    chosen, rows, per_query, ends, sizes, weight_scores = [], [], [], [], [], []
    for name in args.datasets:
        ds = load_beir(name)
        a_docs, a_q = load_vectors(ds, old, "docs"), load_vectors(ds, old, "queries")
        a_log, labels = load_vectors(ds, old, "log"), load_log_labels(ds)
        keep = np.arange(len(ds.query_ids))
        if args.max_queries and args.max_queries < len(keep):
            keep = np.sort(np.random.default_rng(0).choice(len(keep), args.max_queries, replace=False))
        a_q, qids = a_q[keep], [ds.query_ids[i] for i in keep]
        qrels = {q: ds.qrels[q] for q in qids}
        n, log_row = len(ds.doc_ids), {q: i for i, q in enumerate(ds.log_ids)}
        random_seeds = range(0 if args.tune_only else args.seeds)
        orders = {("random", s): get_order("random", name, old, a_docs, s) for s in random_seeds}
        orders["demand", 0] = demand_order(a_docs, a_log, 0)

        for new in args.new_models or MIGRATIONS[old]:
            b_docs, b_q = load_vectors(ds, new, "docs"), load_vectors(ds, new, "queries")[keep]
            b_log = load_vectors(ds, new, "log")

            def old_score(r, a=a_docs, q=a_q):
                return pair_scores(a, q, r)

            def new_score(r, b=b_docs, q=b_q):
                return pair_scores(b, q, r)

            def tune(docs, a_docs=a_docs, b_docs=b_docs, b_log=b_log):
                """nDCG@10 by weight for the past queries with an answer among `docs`."""
                left = answers_in(labels, ds.log_ids, {ds.doc_ids[j] for j in docs})
                ids = sorted(left)
                at = [log_row[q] for q in ids]
                return ids, ndcg_by_weight(a_docs, a_log[at], b_docs, b_log[at], docs, ds.doc_ids, ids, left)

            # test set at p = 1, every weight. Only used to score the choice, never to make it
            test = ndcg_by_weight(a_docs, a_q, b_docs, b_q, np.arange(n), ds.doc_ids, qids, qrels)
            pick = {}
            for (policy, seed), order in orders.items():
                asked, scores = tune(np.sort(migrated_ids(order, TUNE_AT)))
                j = best_weight(scores)
                pick[policy, seed] = WEIGHTS[j]
                chosen.append({"dataset": name, "new_model": new, "order": policy, "seed": seed, "weight": WEIGHTS[j],
                               "n_tune": len(scores), "best_on_test": WEIGHTS[int(test.mean(axis=0).argmax())],
                               "stale": test[:, -1].mean(), "full_rebuild": test[:, 0].mean(),
                               "tuned": test[:, j].mean(), "fixed_0.3": test[:, WEIGHTS.index(0.3)].mean()})
                if policy != "demand":
                    continue
                x, y = test[:, j], test[:, 0]
                lo, hi = bootstrap_ci(x, y) if (x != y).any() else (0.0, 0.0)
                ends.append({"dataset": name, "new_model": new, "weight": WEIGHTS[j], "full_rebuild": y.mean(),
                             "tuned": x.mean(), "mean_diff": (x - y).mean(), "ci_low": lo, "ci_high": hi,
                             "p_value": randomization_test(x, y)})
                sizes += [{"dataset": name, "new_model": new, **r} for r in draw_sizes(scores, test)]
                for kind, names, table in (("past", asked, scores), ("test", qids, test)):
                    weight_scores.append(pd.DataFrame(table, columns=[f"w{w}" for w in WEIGHTS]).assign(
                        dataset=name, new_model=new, queries=kind, query_id=names))

            for (policy, seed), order in [] if args.tune_only else orders.items():
                for frac in ps:
                    m = migrated_ids(order, frac)
                    lists = search_lists(a_docs, a_q, b_docs, b_q, m, np.setdiff1d(np.arange(n), m), K)
                    w = pick[policy, seed] if frac >= TUNE_AT else 0.0
                    found = {"dual_rrf": rrf(lists), "dual_tail": tail(lists),
                             "tuned": fused(lists, old_score, new_score, w)}
                    for strategy, res in found.items():
                        score = evaluate(to_run(*res, ds.doc_ids, qids), qrels)
                        rows.append({"dataset": name, "new_model": new, "order": policy, "seed": seed, "p": frac,
                                     "strategy": strategy, "ndcg@10": score["ndcg@10"]})
                        per_query += [(name, new, policy, seed, frac, strategy, q, v)
                                      for q, v in score["per_query_ndcg"].items()]
            last = chosen[-1]
            print(f"{name} {old}->{new}: weight {last['weight']} from {last['n_tune']:,} past queries (best on test "
                  f"{last['best_on_test']}), nDCG@10 old {last['stale']:.3f}, rebuild {last['full_rebuild']:.3f}, "
                  f"tuned {last['tuned']:.3f}, fixed 0.3 {last['fixed_0.3']:.3f}", flush=True)

    pd.set_option("display.width", 200)
    sizes = pd.DataFrame(sizes)
    sizes.to_csv(out / f"{name_}tune_size.csv", index=False)
    pd.concat(weight_scores).to_csv(out / f"{name_}weight_scores.csv.gz", index=False)
    if args.tune_only:
        print_sizes(sizes)
        print(f"\nSaved {name_}tune_size.csv and {name_}weight_scores.csv.gz in {out}")
        return

    chosen, runs, ends = pd.DataFrame(chosen), pd.DataFrame(rows), pd.DataFrame(ends)
    ends["p_holm"] = holm(ends.p_value)
    ends["significant"] = ends.p_holm < 0.05
    keys = ["dataset", "new_model"]
    pq = pd.DataFrame(per_query, columns=[*keys, "order", "seed", "p", "strategy", "query_id", "ndcg@10"])
    wide = (pq.groupby([*keys, "order", "strategy", "query_id", "p"])["ndcg@10"].mean().unstack("p"))[ps]
    area = pd.Series(_trapz(wide.to_numpy(), ps, axis=1), index=wide.index)
    setups = {"RRF, random": ("random", "dual_rrf"), "dual_tail, random": ("random", "dual_tail"),
              "dual_tail, demand": ("demand", "dual_tail"), "recipe": ("demand", "tuned")}
    tests, table = [], []
    for (d, mdl), g in area.groupby(level=keys):
        g = g.droplevel(keys).unstack(["order", "strategy"])
        curve = wide.loc[(d, mdl)].groupby(["order", "strategy"]).mean()
        full = curve.loc[("random", "dual_tail"), 1.0]
        for label, key in setups.items():
            y = curve.loc[key].to_numpy()
            table.append({"dataset": d, "new_model": mdl, "setup": label, "auc": g[key].mean(),
                          "p_star": first_sustained(ps, y >= 0.95 * full - 1e-9),
                          "p_beat": first_sustained(ps, y >= full - 1e-9), "end": y[-1],
                          "worst_vs_old": (y - y[0]).min()})
        for label in ("RRF, random", "dual_tail, random", "dual_tail, demand"):
            x, y = g[setups["recipe"]].to_numpy(), g[setups[label]].to_numpy()
            lo, hi = bootstrap_ci(x, y) if (x != y).any() else (0.0, 0.0)
            tests.append({"dataset": d, "new_model": mdl, "comparison": f"recipe vs {label}",
                          "auc_diff": (x - y).mean(), "ci_low": lo, "ci_high": hi, "p_value": randomization_test(x, y)})
    tests, table = pd.DataFrame(tests), pd.DataFrame(table)
    tests["p_holm"] = holm(tests.p_value)
    tests["significant"] = tests.p_holm < 0.05
    for df, stem in ((chosen, "chosen"), (runs, "runs"), (ends, "ends"), (tests, "tests"), (table, "curves")):
        df.to_csv(out / f"{name_}{stem}.csv", index=False)
    pq.to_csv(out / f"{name_}per_query.csv.gz", index=False)

    print("\neverything re-embedded: tuned weight against the full rebuild (* = Holm p < 0.05)")
    show = ends.assign(diff=[f"{a:+.4f}{'*' if s else ' '} [{lo:+.4f}, {hi:+.4f}]" for a, s, lo, hi in
                             zip(ends.mean_diff, ends.significant, ends.ci_low, ends.ci_high)])
    print(show[[*keys, "weight", "full_rebuild", "tuned", "diff"]].round(4).to_string(index=False))
    for col, title in (("p_star", "p*: from where it stays at 95% of the full rebuild"),
                       ("p_beat", "from where it stays at or above the full rebuild (nan = never)"),
                       ("worst_vs_old", "worst stage, compared with the old index")):
        print(f"\n{title}")
        print(table.pivot(index=keys, columns="setup", values=col)[list(setups)].round(3).to_string())
    print("\narea under nDCG@10-vs-p, per query (* = Holm p < 0.05)")
    cell = [f"{a:+.4f}{'*' if s else ' '}" for a, s in zip(tests.auc_diff, tests.significant)]
    print(tests.assign(cell=cell).pivot(index=keys, columns="comparison", values="cell").to_string())
    print_sizes(sizes)
    print(f"\nSaved {name_}*.csv in {out}")


if __name__ == "__main__":
    main()
