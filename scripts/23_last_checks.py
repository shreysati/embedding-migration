"""Two last checks: does the recipe hold on HNSW, and does it matter how many scores the line is fitted on?

    uv run python scripts/23_last_checks.py        # both migrations, takes about ten minutes

1. The recipe (popular docs first, old index until 20%, then both models' scores) has only been run with
   exact search. Here its searches use HNSW, set up like E2: the old index is built once and filtered,
   the new one grows as docs arrive, and a list that covers under 10% of the docs is scanned instead.
   The old model's weight is the one E7 picked. Two things to look at: how far it is from exact search,
   and whether it's still above the old index when that one runs on HNSW too.

2. dual_tail fits its line on the best 100 scores of each model. Why 100? This tries 10 to 400, with exact
   search and random orders. The 100 row has to give E1's numbers again.

Most of the time goes into building indexes for the OpenAI vectors. Nothing gets embedded, it only needs
the vectors E7 used and results/e7_chosen.csv.

Writes recipe_hnsw.csv (a row per pair, stage and efSearch) and line_depth.csv (a row per pair, seed, stage
and number of scores).
"""

import argparse
import time

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.config import MIGRATIONS, results_dir
from src.data import load_beir
from src.embed import get_embeddings, is_cached
from src.fusion import MISSING, Lists, fit_line, fused, merge_lists, on_line, pair_scores, search_lists
from src.hnsw_migration import FLAT_BELOW, GrowingIndex, build_hnsw, flat_search
from src.hnsw_migration import search as hnsw_search
from src.metrics import evaluate
from src.migration import migrated_ids, search, to_run
from src.orders import demand_order, get_order

STAGES = [0.2, 0.4, 0.6, 0.8, 1.0]              # the recipe is just the old index before 20%
MID = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
EF = [100, 200, 400]
DEPTHS = [10, 25, 50, 100, 200, 400]
K = 100
PAIR = ["old_model", "dataset", "new_model"]

_trapz = getattr(np, "trapezoid", None) or np.trapz   # renamed in numpy 2.0


def load_vectors(ds, key, kind):
    if not is_cached(ds.name, key, kind):
        raise SystemExit(f"No cached {kind} for {key} on {ds.name}. E7 needs the same ones, see 18_run_e7.py.")
    return get_embeddings(ds, key, kind)[0]


def hnsw_lists(a_index, grown, a_docs, a_q, b_docs, b_q, m, u, ef):
    """The three searches on HNSW. Lists that cover few docs are scanned, like dual_tail_hybrid in E2."""
    n = len(a_docs)

    def clean(res):                              # slots HNSW couldn't fill: row -1, score at the very bottom
        s, r = res
        return np.where(r >= 0, s, np.float32(MISSING)), r

    def old(rows):
        if len(rows) == 0:
            return None
        if len(rows) < FLAT_BELOW * n:
            return clean(flat_search(a_docs, a_q, K, rows))
        return clean(hnsw_search(a_index, a_q, K, ef, allowed=rows, n=n))
    new = flat_search(b_docs, b_q, K, m) if len(m) < FLAT_BELOW * n else grown.search(b_q, K, ef)
    return Lists(old(u), old(m), clean(new))


def tail_at_depth(lists, depth):
    """dual_tail with the line fitted on the best `depth` scores. The merged lists stay at 100 docs."""
    (x, _), (y, r), (s, ru) = lists.m_old, lists.m_new, lists.u_old
    line = fit_line(x[:, :depth], y[:, :depth])
    return merge_lists([(on_line(*line, s[:, :K]), ru[:, :K]), (y[:, :K], r[:, :K])], K)


def first_sustained(ps, ok):
    """Smallest p from which ok holds for every later stage too, or nan."""
    stays = np.flip(np.logical_and.accumulate(np.flip(np.asarray(ok))))
    return float(np.asarray(ps)[stays.argmax()]) if stays.any() else np.nan


def check_recipe(pair, weight, order, a_index, a_docs, a_q, b_docs, b_q, ndcg):
    """The recipe on HNSW and with exact search, at every stage from 20% on."""
    n, grown, done, rows = len(a_docs), GrowingIndex(b_docs.shape[1]), 0, []
    old_exact = ndcg(search(a_docs, a_q, K))
    old_hnsw = {ef: ndcg(hnsw_search(a_index, a_q, K, ef)) for ef in EF}

    def recipe(lists):
        return ndcg(fused(lists, lambda r: pair_scores(a_docs, a_q, r), lambda r: pair_scores(b_docs, b_q, r), weight))
    for p in STAGES:
        m = migrated_ids(order, p)
        u = np.setdiff1d(np.arange(n), m)
        grown.add(b_docs, order[done:len(m)])
        done = len(m)
        exact = recipe(search_lists(a_docs, a_q, b_docs, b_q, m, u, K))
        for ef in EF:
            lists = hnsw_lists(a_index, grown, a_docs, a_q, b_docs, b_q, m, u, ef)
            parts = [x for x in (lists.u_old, lists.m_old, lists.m_new) if x is not None]
            rows.append({**pair, "ef_search": ef, "p": p, "weight": weight, "recipe_hnsw": recipe(lists),
                         "recipe_exact": exact, "old_index_hnsw": old_hnsw[ef], "old_index_exact": old_exact,
                         "missing": np.mean([(r[:, :min(K, n)] < 0).mean() for _, r in parts])})
    rebuild_exact = ndcg(search(b_docs, b_q, K))
    for r in rows:                               # by now the new index has every doc, so it's the rebuild
        r["rebuild_hnsw"] = ndcg(grown.search(b_q, K, r["ef_search"])) if r["p"] == 1 else np.nan
        r["rebuild_exact"] = rebuild_exact
    return rows


def check_depth(pair, orders, a_docs, a_q, b_docs, b_q, ndcg):
    """dual_tail with the line fitted on more or fewer scores, exact search."""
    n, most, rows = len(a_docs), max(DEPTHS), []
    stale, full = ndcg(search(a_docs, a_q, K)), ndcg(search(b_docs, b_q, K))
    for seed, order in enumerate(orders):
        for p in MID:
            m = migrated_ids(order, p)
            lists = search_lists(a_docs, a_q, b_docs, b_q, m, np.setdiff1d(np.arange(n), m), most)
            rows += [{**pair, "seed": seed, "p": p, "depth": d, "ndcg@10": ndcg(tail_at_depth(lists, d)),
                      "stale": stale, "full_rebuild": full} for d in DEPTHS]
    return rows


def same_as_before(new, old_file, old_model, keep, on):
    """Largest difference from an earlier result file, or None if there's nothing to compare with."""
    path = results_dir(old_model) / old_file
    if not path.exists():
        return None
    before = keep(pd.read_csv(path))
    both = new[new.old_model == old_model].merge(before, on=on, suffixes=("", "_before"))
    return (both["ndcg@10"] - both["ndcg@10_before"]).abs().max() if len(both) else None


def p_star(g):
    """From where the recipe stays at 95% of the rebuild, everything on HNSW. 0 if the old index is already there."""
    g = g.sort_values("p")
    ps, y = [0.0, 0.1, *g.p], [g.old_index_hnsw.iloc[0]] * 2 + list(g.recipe_hnsw)   # the old index until 20%
    return first_sustained(ps, np.array(y) >= 0.95 * g.rebuild_hnsw.max() - 1e-9)


def show_recipe(t):
    print("\n\nTHE RECIPE ON HNSW")
    t = t.assign(lost=t.recipe_hnsw - t.recipe_exact, over_old=t.recipe_hnsw - t.old_index_hnsw)
    one, sign = t[t.ef_search == EF[0]], "{:+.4f}".format
    for title, col in (("minus the recipe with exact search", "lost"), ("minus the old index on HNSW", "over_old")):
        print(f"\nnDCG@10 with efSearch {EF[0]}, {title}")
        print(one.pivot(index=PAIR, columns="p", values=col).to_string(float_format=sign))
    rows = []
    for ef, g in t.groupby("ef_search"):
        mid, end = g[g.p < 1], g[g.p == 1]
        gap, old = end.recipe_hnsw - end.rebuild_hnsw, end.old_index_hnsw - end.old_index_exact
        stars = pd.Series({pair: p_star(x) for pair, x in g.groupby(PAIR)})
        rows.append({"efSearch": ef,
                     "recipe vs exact, worst": sign(g.lost.min()), "on average": sign(g.lost.mean()),
                     "old index vs exact, worst": sign(old.min()),
                     "rebuild vs exact, worst": sign((end.rebuild_hnsw - end.rebuild_exact).min()),
                     "recipe above the old index": f"{(mid.over_old > 0).sum()} of {len(mid)} stages",
                     "by at least": sign(mid.over_old.min()),
                     "at the end, vs the rebuild": f"{gap.min():+.4f} to {gap.max():+.4f}",
                     "p* (0 = old index within 5%)": " ".join(f"{x:g}" for x in sorted(stars)),
                     "results missing, at most": f"{g.missing.max():.2%}"})
    print("\nall pairs together, from 20% on")
    print(pd.DataFrame(rows).set_index("efSearch").T.to_string())


def show_depth(t):
    print("\n\nHOW MANY SCORES FOR THE LINE")
    mean = t.groupby([*PAIR, "depth", "p"])[["ndcg@10", "stale", "full_rebuild"]].mean().reset_index()
    mean["off"] = mean["ndcg@10"] - mean.stale - mean.p * (mean.full_rebuild - mean.stale)
    wide = mean.pivot_table(index=[*PAIR, "depth"], columns="p", values="ndcg@10")
    ends = mean.groupby([*PAIR, "depth"])[["stale", "full_rebuild"]].first()
    area = pd.Series(_trapz(np.column_stack([ends.stale, wide, ends.full_rebuild]), [0, *wide.columns, 1], axis=1),
                     index=wide.index).unstack("depth")
    rows = [{"scores": d, "worst below line": g.off.min(), "best above line": g.off.max(), "mean": g.off.mean(),
             "AUC vs 100, lowest": (area[d] - area[100]).min(), "highest": (area[d] - area[100]).max()}
            for d, g in mean.groupby("depth")]
    print(pd.DataFrame(rows).to_string(index=False, float_format="{:+.4f}".format))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old-models", nargs="+", default=list(MIGRATIONS), choices=list(MIGRATIONS))
    p.add_argument("--new-models", nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "fiqa"])
    p.add_argument("--seeds", type=int, default=3, help="random orders for the second check")
    args = p.parse_args()
    recipe_rows, depth_rows = [], []
    for old in args.old_models:
        path = results_dir(old) / "e7_chosen.csv"
        if not path.exists():
            raise SystemExit(f"No {path}. Run scripts/18_run_e7.py --old-model {old} first.")
        chosen = pd.read_csv(path)
        chosen = chosen[chosen.order == "demand"].set_index(["dataset", "new_model"]).weight
        for name in args.datasets:
            ds = load_beir(name)
            qids = ds.query_ids
            a_docs, a_q, a_log = (load_vectors(ds, old, kind) for kind in ("docs", "queries", "log"))

            def ndcg(res, ids=ds.doc_ids, qids=qids, qrels=ds.qrels):
                return evaluate(to_run(*res, ids, qids), qrels)["ndcg@10"]
            popular = demand_order(a_docs, a_log, 0)
            random = [get_order("random", name, old, a_docs, s) for s in range(args.seeds)]
            t0 = time.time()
            a_index = build_hnsw(a_docs)
            for new in args.new_models or MIGRATIONS[old]:
                b_docs, b_q = load_vectors(ds, new, "docs"), load_vectors(ds, new, "queries")
                pair = {"old_model": old, "dataset": name, "new_model": new}
                recipe_rows += check_recipe(pair, float(chosen[name, new]), popular, a_index, a_docs, a_q, b_docs, b_q,
                                            ndcg)
                depth_rows += check_depth(pair, random, a_docs, a_q, b_docs, b_q, ndcg)
                print(f"{name} {old}->{new} done, {time.time() - t0:.0f}s", flush=True)
                t0 = time.time()

    recipe, depth = pd.DataFrame(recipe_rows), pd.DataFrame(depth_rows)
    out = results_dir()
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    recipe.to_csv(out / "recipe_hnsw.csv", index=False)
    depth.to_csv(out / "line_depth.csv", index=False)
    show_recipe(recipe)
    show_depth(depth)

    print("\n\nSAME AS BEFORE? (largest difference, should be 0)")
    exact = recipe[recipe.ef_search == EF[0]].rename(columns={"recipe_exact": "ndcg@10"})
    for old in args.old_models:
        e7 = same_as_before(exact, "e7_runs.csv", old, lambda t: t[(t.order == "demand") & (t.strategy == "tuned")],
                            ["dataset", "new_model", "p"])
        e1 = same_as_before(depth[depth.depth == 100], "e1_runs.csv", old, lambda t: t[t.strategy == "dual_tail"],
                            ["dataset", "new_model", "seed", "p"])
        print(f"{old}: recipe with exact search against E7: {e7}, 100 scores against E1: {e1}")
    print(f"\nSaved recipe_hnsw.csv and line_depth.csv in {out}")


if __name__ == "__main__":
    main()
