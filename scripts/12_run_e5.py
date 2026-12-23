"""E5: can a half-finished migration beat the straight line, or even the finished migration?

    uv run python scripts/12_run_e5.py --datasets scifact --seeds 1     # quick try
    uv run python scripts/12_run_e5.py                                  # MiniLM migration
    uv run python scripts/12_run_e5.py --old-model ada002              # OpenAI migration
    uv run python scripts/12_run_e5.py --datasets quora --max-queries 2000 --seeds 1 --tag quora   # scale test

A calibrated merge under a random order gives stale + p * (rebuild - stale). This runs the two
things that could do better (see src/fusion.py): re-embedding the docs past queries used first
(the demand order), and ranking migrated docs by both models' scores (dual_fused).

The query log is the dataset's train and dev queries, embedded with the old model only:

    uv run python scripts/02_embed.py --kinds log --models minilm
    uv run python scripts/09_embed_api.py --kinds log --models ada002 --go

The oracle order uses the test queries as the log. It's a ceiling, not something you could run.

What it reports:
  ends        nDCG@10 of stale, the full rebuild, and "both": every doc re-embedded, old vectors
              kept, ranked by both models. Tested query by query against the rebuild
  vs_line     area under nDCG@10-vs-p minus the area under the straight line from stale to rebuild
  p_beat      smallest p from which dual_fused stays at or above the full rebuild
  tests       dual_fused against dual_tail, and the demand order against random, on per-query AUC
              (mean over seeds first), paired randomization tests, Holm-corrected
  weights     nDCG@10 at p = 1 for old-model weights from 0 to 1. For the sensitivity plot only:
              the weight used everywhere else was fixed beforehand

If e4_runs.csv is there, the rows both experiments share are checked against it.

Writes e5_runs.csv, e5_summary.csv, e5_auc.csv, e5_ends.csv, e5_tests.csv, e5_weights.csv and
e5_per_query.csv.gz (with --tag quora: e5_quora_runs.csv and so on).
"""

import argparse
import time

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.calibration import _top_stats, reference_rows
from src.config import MIGRATIONS, results_dir
from src.data import load_beir
from src.embed import get_embeddings, is_cached
from src.fusion import (
    OLD_WEIGHT,
    Lists,
    expected_line,
    fused,
    merge_lists,
    pair_scores,
    rrf,
    search_lists,
    tail,
    unpaired,
)
from src.metrics import evaluate
from src.migration import migrated_ids, search, share_from_m, to_run
from src.orders import demand_order, get_order
from src.stats import bootstrap_ci, holm, randomization_test

P_VALUES = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
ORDERS = ["random", "demand", "oracle"]
SHOWN = ["dual_rrf", "dual_tail_unpaired", "dual_refz", "dual_tail", "dual_fused"]
WEIGHTS = [round(0.1 * i, 1) for i in range(11)]
K = 100

_trapz = getattr(np, "trapezoid", None) or np.trapz   # renamed in numpy 2.0


def load_vectors(ds, key, kind):
    if not is_cached(ds.name, key, kind):
        how = "09_embed_api.py --go" if key in ("ada002", "te3small", "te3large") else "02_embed.py"
        raise SystemExit(f"No cached {kind} for {key} on {ds.name}. Run scripts/{how} --kinds {kind} --models {key}.")
    return get_embeddings(ds, key, kind)[0]


def refz(lists, stats, k=K):
    """Weaviate's reference z-score fusion on ready-made lists (same as calibration.dual_refz)."""
    if lists.m_new is None or lists.u_old is None:
        return lists.u_old or lists.m_new
    (mu_a, sd_a), (mu_b, sd_b) = stats
    (sa, ra), (sb, rb) = lists.u_old, lists.m_new
    return merge_lists([((sa - mu_a) / sd_a, ra), ((sb - mu_b) / sd_b, rb)], k)


def auc(ps, ys):
    order = np.argsort(ps)
    return float(_trapz(np.asarray(ys)[order], np.asarray(ps)[order]))


def first_sustained(ps, ok):
    """Smallest p from which ok holds for every later stage too, or nan."""
    order = np.argsort(ps)
    ps, ok = np.asarray(ps)[order], np.asarray(ok)[order]
    stays = np.flip(np.logical_and.accumulate(np.flip(ok)))
    return float(ps[stays.argmax()]) if stays.any() else np.nan


def compare(x, y):
    """Paired comparison of two per-query arrays: mean difference, 95% interval, p-value."""
    lo, hi = bootstrap_ci(x, y)
    return {"mean_diff": float((x - y).mean()), "ci_low": lo, "ci_high": hi, "p_value": randomization_test(x, y),
            "n_queries": len(x)}


def check_against_e4(runs, out):
    """The strategies E4 also ran, under the random order, should give the same numbers here."""
    path = out / "e4_runs.csv"
    if not path.exists():
        return
    keys = ["dataset", "new_model", "order", "seed", "p", "strategy"]
    both = runs[keys + ["ndcg@10"]].merge(pd.read_csv(path)[keys + ["ndcg@10"]], on=keys, suffixes=("_e5", "_e4"))
    if len(both):
        diff = (both["ndcg@10_e5"] - both["ndcg@10_e4"]).abs().max()
        print(f"\ncheck: {both.strategy.nunique()} strategies shared with E4, {len(both)} rows: "
              f"max difference {diff:.2g}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS))
    p.add_argument("--new-models", nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "fiqa"])
    p.add_argument("--orders", nargs="+", default=ORDERS, choices=ORDERS)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--ps", nargs="+", type=float, default=P_VALUES)
    p.add_argument("--max-queries", type=int, default=0, help="use a fixed random sample of the test queries")
    p.add_argument("--tag", default="", help="put this in the file names, so other results aren't overwritten")
    args = p.parse_args()

    old, name_ = args.old_model, f"e5_{args.tag}_" if args.tag else "e5_"
    out = results_dir(old)
    out.mkdir(parents=True, exist_ok=True)
    rows, per_query, weights = [], [], []
    for name in args.datasets:
        ds = load_beir(name)
        a_docs, a_q = load_vectors(ds, old, "docs"), load_vectors(ds, old, "queries")
        keep = np.arange(len(ds.query_ids))
        if args.max_queries and args.max_queries < len(keep):
            keep = np.sort(np.random.default_rng(0).choice(len(keep), args.max_queries, replace=False))
        a_q, qids = a_q[keep], [ds.query_ids[i] for i in keep]
        qrels = {q: ds.qrels[q] for q in qids}
        n = len(ds.doc_ids)
        orders = {}
        for policy in args.orders:
            t0 = time.time()
            for seed in range(args.seeds):
                if policy == "random":
                    orders[policy, seed] = get_order("random", name, old, a_docs, seed)
                else:
                    log = load_vectors(ds, old, "log") if policy == "demand" else a_q
                    orders[policy, seed] = demand_order(a_docs, log, seed)
                    if seed and np.array_equal(orders[policy, seed], orders[policy, 0]):
                        del orders[policy, seed]      # the log reached every doc, so there's nothing random left
                        break
            source = {"random": "", "demand": f" from {len(ds.log_ids):,} logged queries",
                      "oracle": " from the test queries"}[policy]
            print(f"{name}: {policy} order{source}, {sum(k[0] == policy for k in orders)} seed(s), "
                  f"{time.time() - t0:.0f}s")

        stale = to_run(*search(a_docs, a_q, K), ds.doc_ids, qids)
        for new in args.new_models or MIGRATIONS[old]:
            b_docs, b_q = load_vectors(ds, new, "docs"), load_vectors(ds, new, "queries")[keep]
            s_full, i_full = search(b_docs, b_q, K)
            fixed = {"stale": stale, "full_rebuild": to_run(s_full, i_full, ds.doc_ids, qids)}

            def old_score(r, a=a_docs, q=a_q):
                return pair_scores(a, q, r)

            def new_score(r, b=b_docs, q=b_q):
                return pair_scores(b, q, r)

            # p = 1 with the old vectors kept, at every weight. w = 0 has to give the full rebuild back
            whole = Lists(None, search(a_docs, a_q, K), (s_full, i_full))
            for w in WEIGHTS:
                score = evaluate(to_run(*fused(whole, old_score, new_score, w), ds.doc_ids, qids), qrels)
                weights.append({"dataset": name, "new_model": new, "old_weight": w, "ndcg@10": score["ndcg@10"]})

            print(f"\n{name} {old}->{new}")
            for (policy, seed), order in orders.items():
                ref = reference_rows(n, seed)
                stats = _top_stats(a_q @ a_docs[ref].T, 50), _top_stats(b_q @ b_docs[ref].T, 50)
                line = {s: [] for s in ("dual_tail_unpaired", "dual_tail", "dual_fused")}
                for frac in args.ps:
                    m = migrated_ids(order, frac)
                    u = np.setdiff1d(np.arange(n), m)
                    lists = search_lists(a_docs, a_q, b_docs, b_q, m, u, K)
                    found = {"dual_rrf": rrf(lists), "dual_tail_unpaired": unpaired(lists, len(m) / n),
                             "dual_refz": refz(lists, stats), "dual_tail": tail(lists),
                             "dual_fused": fused(lists, old_score, new_score)}
                    results = fixed | {s: to_run(*v, ds.doc_ids, qids) for s, v in found.items()}
                    m_ids = {ds.doc_ids[j] for j in m}
                    for strategy, run in results.items():
                        score = evaluate(run, qrels)
                        rows.append({"dataset": name, "new_model": new, "order": policy, "seed": seed, "p": frac,
                                     "strategy": strategy, "ndcg@10": score["ndcg@10"],
                                     "recall@100": score["recall@100"], "top10_from_m": share_from_m(run, m_ids)})
                        per_query += [(name, new, policy, seed, frac, strategy, q, v)
                                      for q, v in score["per_query_ndcg"].items()]
                        if strategy in line and frac > 0:
                            line[strategy].append(f"{frac:g}:{score['ndcg@10']:.3f}")
                for strategy, cells in line.items():
                    print(f"  {policy:7} seed {seed}  {strategy:18} " + "  ".join(cells))
            pd.DataFrame(rows).to_csv(out / f"{name_}runs.csv", index=False)   # save as we go

    runs = pd.DataFrame(rows)
    runs.to_csv(out / f"{name_}runs.csv", index=False)
    pd.DataFrame(weights).to_csv(out / f"{name_}weights.csv", index=False)
    pq = pd.DataFrame(per_query, columns=["dataset", "new_model", "order", "seed", "p", "strategy",
                                          "query_id", "ndcg@10"])
    pq.to_csv(out / f"{name_}per_query.csv.gz", index=False)
    if not args.max_queries:
        check_against_e4(runs, out)
    keys = ["dataset", "new_model", "order", "strategy", "p"]
    summary = runs.groupby(keys)[["ndcg@10", "top10_from_m"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out / f"{name_}summary.csv", index=False)

    # area under each curve against the straight line, and where dual_fused passes the rebuild
    aucs = []
    for (d, mdl, pol), g in summary.groupby(["dataset", "new_model", "order"]):
        old_ndcg = g[g.strategy == "stale"]["ndcg@10_mean"].mean()
        full = g[g.strategy == "full_rebuild"]["ndcg@10_mean"].mean()
        for strat, h in g[g.strategy.isin(SHOWN)].groupby("strategy"):
            y = h["ndcg@10_mean"].to_numpy()
            aucs.append({"dataset": d, "new_model": mdl, "order": pol, "strategy": strat, "auc": auc(h.p, y),
                         "vs_line": auc(h.p, y) - auc(h.p, expected_line(old_ndcg, full, h.p)),
                         "p_beat": first_sustained(h.p, y >= full - 1e-9)})
    aucs = pd.DataFrame(aucs)
    aucs.to_csv(out / f"{name_}auc.csv", index=False)

    # everything below is per query, averaged over seeds first
    pq = pq.groupby(keys + ["query_id"], as_index=False)["ndcg@10"].mean()
    wide = pq.pivot_table(index=["dataset", "new_model", "order", "strategy", "query_id"],
                          columns="p", values="ndcg@10")
    ends = []
    if 1.0 in wide.columns:
        for (d, mdl), g in wide.xs(args.orders[0], level="order").groupby(["dataset", "new_model"]):
            g = g.droplevel(["dataset", "new_model"])[1.0].unstack("strategy")
            ends.append({"dataset": d, "new_model": mdl, "stale": g.stale.mean(), "full_rebuild": g.full_rebuild.mean(),
                         "both": g.dual_fused.mean(), **compare(g.dual_fused.to_numpy(), g.full_rebuild.to_numpy())})
        ends = pd.DataFrame(ends)
        ends["p_holm"] = holm(ends.p_value)
        ends["significant"] = ends.p_holm < 0.05
        ends.to_csv(out / f"{name_}ends.csv", index=False)

    grid = np.array(sorted(wide.columns))
    q_auc = pd.Series(_trapz(wide[grid].to_numpy(), grid, axis=1), index=wide.index, name="auc")
    tests = []
    for (d, mdl), g in q_auc.groupby(["dataset", "new_model"]):
        t = g.droplevel(["dataset", "new_model"]).unstack(["order", "strategy"])
        pairs = [(f"dual_fused vs dual_tail, {o}", (o, "dual_fused"), (o, "dual_tail"))
                 for o in args.orders if o != "oracle"]
        if {"demand", "random"} <= set(args.orders):
            pairs += [(f"demand vs random, {s}", ("demand", s), ("random", s)) for s in SHOWN]
            pairs += [(f"{s} vs dual_tail, demand", ("demand", s), ("demand", "dual_tail"))
                      for s in ("dual_tail_unpaired", "dual_refz")]
        for label, x, y in pairs:
            tests.append({"dataset": d, "new_model": mdl, "comparison": label,
                          **compare(t[x].to_numpy(), t[y].to_numpy())})
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm"] = holm(tests.p_value)
        tests["significant"] = tests.p_holm < 0.05
    tests.to_csv(out / f"{name_}tests.csv", index=False)

    pd.set_option("display.width", 200)
    if len(ends):
        print(f"\nthe two ends, and both models' scores for every doc (old weight {OLD_WEIGHT})")
        t = ends.assign(diff=ends.apply(lambda r: f"{r.mean_diff:+.4f}{'*' if r.significant else ' '}", axis=1),
                        ci=ends.apply(lambda r: f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]", axis=1))
        cols = ["dataset", "new_model", "stale", "full_rebuild", "both", "diff", "ci"]
        print(t[cols].round(4).to_string(index=False))
        print("diff = both minus full rebuild, * = Holm p < 0.05")
    for pol in args.orders:
        print(f"\n{pol} order: area under nDCG@10-vs-p minus the straight line (0 = on the line)")
        sub = aucs[aucs.order == pol]
        print(sub.pivot(index=["dataset", "new_model"], columns="strategy", values="vs_line")[SHOWN]
              .round(4).to_string())
    print("\nsmallest p from which dual_fused stays at or above the full rebuild (nan = never)")
    print(aucs[aucs.strategy == "dual_fused"].pivot(index=["dataset", "new_model"], columns="order",
                                                    values="p_beat").to_string())
    if len(tests):
        print("\nper-query AUC differences (* = Holm p < 0.05)")
        t = tests.assign(cell=tests.apply(lambda r: f"{r.mean_diff:+.4f}{'*' if r.significant else ' '}", axis=1))
        print(t.pivot(index="comparison", columns=["dataset", "new_model"], values="cell").to_string())
    print("\nnDCG@10 at p = 1 by old-model weight (0 = full rebuild, 1 = old model's order)")
    print(pd.DataFrame(weights).pivot(index=["dataset", "new_model"], columns="old_weight", values="ndcg@10")
          .round(3).to_string())
    print(f"\nSaved {name_}*.csv in {out}")


if __name__ == "__main__":
    main()
