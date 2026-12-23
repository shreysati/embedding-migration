"""RRF once more, this time deciding who wins ties.

    uv run python scripts/19_rrf_ties.py                          # MiniLM migration
    uv run python scripts/19_rrf_ties.py --old-model ada002      # OpenAI migration
    uv run python scripts/19_rrf_ties.py --datasets quora --new-models bge --max-queries 2000 --seeds 1 --tag quora

RRF scores a doc by its rank, and mid-migration no doc is in both lists. So the best doc of the old
index and the best doc of the new one get exactly the same score, and so do the second best, and so
on. RRF doesn't say which of the two goes first. In E1 to E7 they stayed tied and the evaluation
went by doc id, which is as good as random.

It matters a lot. If the first place goes to the wrong list, a query whose answer was on top now has
it in second place, and that alone costs over a third of its nDCG@10. So this runs RRF three ways:

    doc id   as in E1 to E7
    old      the old index's doc first, every time
    new      the new index's doc first, every time

and calls "RRF at its best" the one that lets the bigger side go first: old below p = 0.5, new above.
That's the version the calibrated merge has to beat.

dual_tail, the old index and the full rebuild are read from E1 (E5 for Quora), same orders and same
queries, and the "doc id" rows have to match the ones there.

Writes rrf_runs.csv, rrf_per_query.csv.gz and rrf_tests.csv (with --tag quora: rrf_quora_...).
"""

import argparse

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.config import MIGRATIONS, results_dir
from src.data import load_beir
from src.embed import get_embeddings, is_cached
from src.fusion import Lists, rrf
from src.metrics import evaluate
from src.migration import migrated_ids, search, to_run
from src.orders import get_order
from src.stats import bootstrap_ci, holm, randomization_test

P_VALUES = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
RULES = {"doc id": None, "old": "old", "new": "new"}
KEYS = ["dataset", "new_model", "p"]
K = 100


def load_vectors(ds, key, kind):
    if not is_cached(ds.name, key, kind):
        raise SystemExit(f"No cached {kind} for {key} on {ds.name}. Run the embedding scripts first.")
    return get_embeddings(ds, key, kind)[0]


def at_its_best(pq):
    """The rows of the tie rule that lets the bigger side go first."""
    return pq[pq["first"] == np.where(pq.p < 0.5, "old", "new")]


def earlier_results(out, tag):
    """Per-query scores of the other strategies under the same random orders."""
    if not tag:
        pq = pd.read_csv(out / "e1_per_query.csv.gz", dtype={"query_id": str})
    else:
        pq = pd.read_csv(out / f"e5_{tag}_per_query.csv.gz", dtype={"query_id": str})
        pq = pq[pq.order == "random"]
    return pq[pq.strategy.isin(["stale", "full_rebuild", "dual_rrf", "dual_tail"])]


def compare(best, earlier):
    """RRF at its best against the old index and against dual_tail, query by query, at every stage."""
    index = [*KEYS, "query_id"]
    x = best.groupby(index)["ndcg@10"].mean()                  # over seeds first
    y = earlier.groupby([*index, "strategy"])["ndcg@10"].mean().unstack("strategy").reindex(x.index)
    rows = []
    for name in ("stale", "dual_tail"):
        for key, g in x.groupby(level=KEYS):
            a, b = g.to_numpy(), y.loc[g.index, name].to_numpy()
            lo, hi = bootstrap_ci(a, b)
            rows.append({**dict(zip(KEYS, key)), "against": name, "rrf": a.mean(), "other": b.mean(),
                         "mean_diff": (a - b).mean(), "ci_low": lo, "ci_high": hi, "p_value": randomization_test(a, b)})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p_value)
    t["significant"] = t.p_holm < 0.05
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS))
    p.add_argument("--new-models", nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "fiqa"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--ps", nargs="+", type=float, default=P_VALUES)
    p.add_argument("--max-queries", type=int, default=0, help="use a fixed random sample of the test queries")
    p.add_argument("--tag", default="", help="put this in the file names, so other results aren't overwritten")
    args = p.parse_args()

    old, name_ = args.old_model, f"rrf_{args.tag}_" if args.tag else "rrf_"
    out = results_dir(old)
    runs, per_query = [], []
    for name in args.datasets:
        ds = load_beir(name)
        a_docs, a_q = load_vectors(ds, old, "docs"), load_vectors(ds, old, "queries")
        keep = np.arange(len(ds.query_ids))
        if args.max_queries and args.max_queries < len(keep):
            keep = np.sort(np.random.default_rng(0).choice(len(keep), args.max_queries, replace=False))
        a_q, qids = a_q[keep], [ds.query_ids[i] for i in keep]
        qrels, n = {q: ds.qrels[q] for q in qids}, len(ds.doc_ids)
        new_models = args.new_models or MIGRATIONS[old]
        vecs = {new: (load_vectors(ds, new, "docs"), load_vectors(ds, new, "queries")[keep]) for new in new_models}
        for seed in range(args.seeds):
            order = get_order("random", name, old, a_docs, seed)
            for frac in args.ps:
                m = migrated_ids(order, frac)
                u = np.setdiff1d(np.arange(n), m)
                s, i = search(a_docs[u], a_q, K)
                u_old = s, u[i]
                for new, (b_docs, b_q) in vecs.items():
                    s, i = search(b_docs[m], b_q, K)
                    lists = Lists(u_old, None, (s, m[i]))
                    for rule, first in RULES.items():
                        score = evaluate(to_run(*rrf(lists, K, first), ds.doc_ids, qids), qrels)
                        runs.append((name, new, seed, frac, rule, score["ndcg@10"]))
                        per_query += [(name, new, seed, frac, rule, q, v) for q, v in score["per_query_ndcg"].items()]
        print(f"{name} done", flush=True)

    columns = ["dataset", "new_model", "seed", "p", "first"]
    runs = pd.DataFrame(runs, columns=[*columns, "ndcg@10"])
    pq = pd.DataFrame(per_query, columns=[*columns, "query_id", "ndcg@10"]).astype({"query_id": str})
    runs.to_csv(out / f"{name_}runs.csv", index=False)
    pq.to_csv(out / f"{name_}per_query.csv.gz", index=False)

    earlier = earlier_results(out, args.tag)
    same = ["dataset", "new_model", "seed", "p", "query_id"]
    both = pq[pq["first"] == "doc id"].merge(earlier[earlier.strategy == "dual_rrf"], on=same, suffixes=("", "_before"))
    print(f"\ncheck: {len(both):,} of {(pq['first'] == 'doc id').sum():,} scores are in the earlier results too, "
          f"max difference {(both['ndcg@10'] - both['ndcg@10_before']).abs().max():.2g}")

    ends = earlier.groupby(["dataset", "new_model", "strategy"])["ndcg@10"].mean().unstack("strategy")
    means = runs.groupby(["dataset", "new_model", "p", "first"])["ndcg@10"].mean().unstack("first")
    stale = ends.stale.reindex(means.index.droplevel("p")).to_numpy()
    full = ends.full_rebuild.reindex(means.index.droplevel("p")).to_numpy()
    frac = means.index.get_level_values("p").to_numpy()
    means["best"] = np.where(frac < 0.5, means.old, means.new)
    pd.set_option("display.width", 200)
    print("\nRRF compared with the old index alone, by who wins ties (best = the bigger side)")
    for rule in [*RULES, "best"]:
        d = means[rule].to_numpy() - stale
        off = means[rule].to_numpy() - (stale + frac * (full - stale))
        print(f"  {rule:7} below it at {(d < 0).sum()} of {len(d)} stages, worst {d.min():+.4f} "
              f"({100 * (d / stale).min():+.1f}%), on average {off.mean():+.4f} from the straight line")
    tests = compare(at_its_best(pq), earlier)
    tests.to_csv(out / f"{name_}tests.csv", index=False)
    for against, title in (("stale", "the old index"), ("dual_tail", "dual_tail")):
        t = tests[tests.against == against]
        better, worse = (t.significant & (t.mean_diff > 0)).sum(), (t.significant & (t.mean_diff < 0)).sum()
        print(f"\nRRF at its best minus {title} (* = Holm p < 0.05): significantly better at {better} and worse at "
              f"{worse} of {len(t)} stages")
        cell = [f"{a:+.3f}{'*' if s else ' '}" for a, s in zip(t.mean_diff, t.significant)]
        print(t.assign(cell=cell).pivot(index=["dataset", "new_model"], columns="p", values="cell").to_string())
    print(f"\nSaved {name_}*.csv in {out}")


if __name__ == "__main__":
    main()
