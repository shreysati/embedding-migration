"""Prints the numbers quoted in the paper, section by section, with the files they come from.

    uv run python scripts/21_paper_numbers.py

It only reads the CSVs in results/, so it takes a few seconds. Use it to look up where a number comes
from, or to see what would change in the paper after an experiment is run again.
"""

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.config import MIGRATIONS, results_dir

MID = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]        # the stages between the two ends
PAIR = ["old_model", "dataset", "new_model"]

_trapz = getattr(np, "trapezoid", None) or np.trapz   # renamed in numpy 2.0


def read(name, quora=False):
    """One file from both migrations' result folders, or its Quora version (e5_runs.csv -> e5_quora_runs.csv)."""
    if quora:
        name = name.replace("_", "_quora_", 1)
    found = [pd.read_csv(results_dir(old) / name, dtype={"query_id": str}).assign(old_model=old)
             for old in MIGRATIONS if (results_dir(old) / name).exists()]
    if not found:
        raise SystemExit(f"{name} isn't there yet.")
    return pd.concat(found, ignore_index=True)


def read_all(name):
    return pd.concat([read(name), read(name, quora=True)], ignore_index=True)


def section(title, files):
    print(f"\n\n{title}\n{'=' * len(title)}\n(from {files})")


def label(r):
    return f"{r.dataset} {r.old_model}->{r.new_model}"


def e1(col):
    """E1 averaged over seeds, one column per strategy, at the stages between the ends. Procrustes adapters."""
    s = read("e1_summary.csv")
    s = s[s.adapter.fillna("-").isin(["-", "procrustes"]) & s.p.isin(MID)]
    return s.pivot_table(index=[*PAIR, "p"], columns="strategy", values=col).reset_index()


def line(t):
    return t.stale + t.p * (t.full_rebuild - t.stale)


def significant(t):
    up, down = (t.significant & (t.mean_diff > 0)).sum(), (t.significant & (t.mean_diff < 0)).sum()
    return f"{len(t)} tests, significantly better in {up}, worse in {down}, {t.mean_diff.mean():+.4f} on average"


def score_scales():
    if (results_dir() / "score_scales.csv").exists():
        section("1 Introduction: the two models' scores", "score_scales.csv")
        print(pd.read_csv(results_dir() / "score_scales.csv").round(3).to_string(index=False))


def drift_adapter():
    section("5.1 Drift-Adapter", "e0_summary.csv")
    t = pd.read_csv(results_dir() / "e0_summary.csv").set_index("method")
    t = t[["r10_arr_mean", "paper_r10_arr", "batch_latency_us_mean", "latency_us_mean", "paper_latency_us",
           "recall@10_old_truth_mean"]]
    print(t.round(3).to_string())


def which_strategy():
    section("5.2 Which strategy", "e1_summary.csv, e1_significance.csv")
    for what, names in (("ndcg@10", ["query_adapter", "mixed_calibrated", "dual_sized", "dual_calibrated",
                                     "dual_rrf_all_a", "dual_tail"]),
                        ("recall@100", ["dual_rrf", "dual_sized", "dual_tail"])):
        t = e1(f"{what}_mean")
        for name in names:
            off = t[name] - line(t)
            print(f"{what}, {name}: below the old index at {(t[name] < t.stale).sum()} of {len(t)} stages, "
                  f"{off.mean():+.4f} from the line on average ({off.min():+.4f} to {off.max():+.4f})")
    t = e1("ndcg@10_mean")
    above = sorted({label(r) for r in t[t.query_adapter > t.stale].itertuples()})
    print("the query adapter is only above the old index on", ", ".join(above))
    t = e1("top10_from_m_mean")
    print(f"dual_sized: migrated docs' share of the top 10 is {(t.dual_sized - t.p).abs().mean():.4f} off on average")
    t = t[(t.dataset == "fiqa") & (t.new_model == "bge") & (t.p == 0.4)]
    print(f"dual_calibrated on fiqa -> bge at p = 0.4: that share is {t.dual_calibrated.iloc[0]:.3f}")
    s = read("e1_significance.csv")
    print("dual_tail against the old index:", significant(s[s.baseline == "stale"]))
    print("dual_tail against the others:", significant(s[s.baseline != "stale"]))


def rrf_ties():
    section("5.2 RRF by who goes first in a tie", "rrf_runs.csv, rrf_tests.csv, e1_summary.csv")
    r = read("rrf_runs.csv").groupby([*PAIR, "p", "first"])["ndcg@10"].mean().unstack("first").reset_index()
    r = r.merge(e1("ndcg@10_mean")[[*PAIR, "p", "stale", "full_rebuild"]], on=[*PAIR, "p"])
    r["best"] = np.where(r.p < 0.5, r.old, r.new)
    for rule in ("doc id", "new", "old", "best"):
        d, off = r[rule] - r.stale, (r[rule] - line(r))[r.p == 0.05]
        print(f"{rule:6} below the old index at {(d < 0).sum()} of {len(r)} stages, worst {d.min():+.3f} "
              f"({100 * (d / r.stale).min():+.0f}%), {off.mean():+.3f} from the line at p = 0.05")
    three = r[["doc id", "new", "old"]]
    print(f"the tie rule alone moves nDCG@10 by up to {(three.max(axis=1) - three.min(axis=1)).max():.3f}")
    print(f"with the best of the rules at every single stage, RRF is still below the old index at "
          f"{(three.max(axis=1) < r.stale).sum()} of {len(r)}")
    t = read("rrf_tests.csv")
    print("RRF at its best against the old index:", significant(t[t.against == "stale"]))
    print("RRF at its best against dual_tail:", significant(t[t.against == "dual_tail"]))


def hnsw():
    section("5.3 HNSW", "e2_runs.csv, rq2_diagnosis.csv")
    e = read("e2_runs.csv")
    keys = [*PAIR, "seed", "p", "ef_search"]
    old = e[e.strategy == "stale"].set_index(keys)["ndcg@10"]
    for name in ("dual_tail", "dual_tail_hybrid"):
        g = e[e.strategy == name]
        against_old = g["ndcg@10"].to_numpy() - old.loc[pd.MultiIndex.from_frame(g[keys])].to_numpy()
        print(f"{name}: {len(g)} runs, at worst {g.short.max():.0%} of the results missing, "
              f"{(g['ndcg@10'] - g['exact_ndcg@10']).min():+.4f} against exact search, "
              f"{against_old.min():+.4f} against the old index")
    g = e[(e.strategy == "mixed_calibrated") & (e.p == 0.05)]
    g = g.rename(columns={"recall10_migrated_docs": "real", "recall10_unmigrated_docs": "translated"})
    print("\nmixed index, p = 0.05: share of exact search's top 10 that HNSW finds")
    print(g.groupby(["old_model", "ef_search"])[["real", "translated"]].mean().round(3).to_string())
    g = g[g.dataset == "fiqa"].groupby(["old_model", "new_model", "ef_search"])
    print("on fiqa only\n" + g[["real", "translated"]].mean().round(3).to_string())
    d = read("rq2_diagnosis.csv")
    print(f"\nHNSW missed {d.n_missed.sum():,} docs and {d.n_both.sum():,} of them were cut off. "
          f"{d.n_cut_off.sum() - d.n_both.sum():,} more were cut off and found anyway")
    d = d[(d.p == 0.05) & (d.ef_search == 100) & (d.dataset == "fiqa")]
    d = d.pivot_table(index=["old_model", "new_model"], columns="group", values=["cut_off", "in_links", "length"])
    print("fiqa, p = 0.05, efSearch 100\n" + d.round(3).to_string())


def order():
    section("5.4 What to re-embed first", "e3_order_tests.csv, e4_tests.csv, e5_tests.csv, e5_summary.csv")
    t = read("e3_order_tests.csv")
    s = t[t.order == "stratified"]
    print(f"stratified against random: {s.significant.sum()} of {len(s)} tests significant")
    for r in t[(t.order == "coverage") & t.significant].itertuples():
        print(f"coverage-first against random, {r.strategy}, {label(r)}: {r.auc_diff_vs_random:+.4f} AUC")
    diff = "auc_diff_vs_dual_tail"
    t = read("e4_tests.csv").groupby(["order", "strategy"])
    t = t.agg(mean=(diff, "mean"), low=(diff, "min"), high=(diff, "max"), significant=("significant", "sum"))
    print("\nAUC minus dual_tail's, 12 pairs\n" + t.loc[["random", "clusters"]].round(4).to_string())
    t = read("e5_tests.csv")
    t = t[t.comparison == "demand vs random, dual_tail"]
    print(f"\npopular-first against random, dual_tail: significant on {t.significant.sum()} of {len(t)} pairs")
    for r in t[t.significant].itertuples():
        print(f"  {label(r)}: {r.mean_diff:+.4f} AUC")
    s = read("e5_summary.csv")
    s = s[s.strategy == "dual_tail"].pivot_table(index=[*PAIR, "order"], columns="p", values="ndcg@10_mean")
    for key in (("ada002", "fiqa", "te3large"), ("minilm", "fiqa", "mpnet")):
        g = s.loc[key]
        start, end = g.loc["random", [0.0, 1.0]]
        back = ", ".join(f"{k} {v:.0%}" for k, v in ((g[0.4] - start) / (end - start)).items())
        print(f"  {'->'.join(key)}, share of the gain back at p = 0.4: {back} (oracle = made from the test queries)")


def beating_the_line():
    section("5.5 Beating the line", "e5_ends.csv, e7_ends.csv, e7_tune_size.csv, recipe_*.csv")
    ends, tuned = read_all("e5_ends.csv").set_index(PAIR), read_all("e7_ends.csv").set_index(PAIR)
    sizes = read_all("e7_tune_size.csv")
    show = pd.DataFrame({"gain": ends.full_rebuild - ends.stale, "w = 0.3": ends.mean_diff, "sig": ends.significant,
                         "w": tuned.weight, "chosen w": tuned.mean_diff, "sig ": tuned.significant})
    if "rule" in sizes:
        careful = sizes[sizes["all"] & (sizes.rule == "cautious")].set_index(PAIR)
        show["careful w"] = careful.mean_change
    print("everything re-embedded, both models' scores minus the full rebuild")
    print(show.sort_values("gain").round(4).to_string())
    if "rule" in sizes:
        for rule, g in sizes[sizes.n_labelled == 50].groupby("rule"):
            print(f"50 labelled queries, {rule} rule: up to {g.share_worse.max():.0%} of draws lose more than 0.005")

    s, t, p = (pd.read_csv(results_dir() / f"recipe_{x}.csv") for x in ("stages", "tests", "summary"))
    print("\nrecipe from 20% on, against the old index:", significant(s))
    print(f"  above it at {(s.mean_diff > 0).sum()} of {len(s)} stages, lowest {s.mean_diff.min():+.4f}, "
          f"median {s.mean_diff.median():+.4f}")
    for against, g in t.groupby("against"):
        print(f"recipe's AUC minus {against}'s, {g.mean_diff.min():+.3f} to {g.mean_diff.max():+.3f}: {significant(g)}")
    behind = p[p.old_index < 0.95 * p.full_rebuild]
    stars = ", ".join(str(x) for x in sorted(behind.p_star_recipe))
    print(f"{len(behind)} pairs with the old index over 5% behind. The recipe's p* there: {stars}")
    at = behind.merge(s[[*PAIR, "p", "recipe"]], on=PAIR)
    at = at[np.isclose(at.p, at.p_star_recipe)]
    gain = (at.recipe - at.old_index) / (at.full_rebuild - at.old_index)
    print(f"  at p* it has {gain.min():.0%} to {gain.max():.0%} of the upgrade's gain, "
          f"{gain.median():.0%} in the median")


def last_checks():
    """How many scores the calibration line needs, and the recipe on HNSW."""
    section("5.2 Number of pairs, 5.5 The recipe on HNSW", "line_depth.csv, recipe_hnsw.csv")
    d = pd.read_csv(results_dir() / "line_depth.csv")
    curves = d.groupby([*PAIR, "depth", "p"])["ndcg@10"].mean().unstack("p")
    ends = d.groupby([*PAIR, "depth"])[["stale", "full_rebuild"]].first()
    area = _trapz(np.column_stack([ends.stale, curves, ends.full_rebuild]), [0, *curves.columns, 1], axis=1)
    area = pd.Series(area, index=curves.index).unstack("depth")
    for depth in area.columns.drop(100):
        off = area[depth] - area[100]
        print(f"line fitted on {depth} scores instead of 100: {off.min():+.4f} to {off.max():+.4f} AUC")
    r = pd.read_csv(results_dir() / "recipe_hnsw.csv")
    for ef, g in r.groupby("ef_search"):
        lost, mid = g.recipe_hnsw - g.recipe_exact, g[g.p < 1]
        over = mid.recipe_hnsw - mid.old_index_hnsw
        print(f"recipe on HNSW, efSearch {ef}: {lost.min():+.4f} against exact search at worst, above the old index "
              f"at {(over > 0).sum()} of {len(over)} stages (lowest {over.min():+.4f}), "
              f"at most {g.missing.max():.0%} of the results missing")
    gone = r[r.ef_search == 100].pivot_table(index=PAIR, columns="p", values="missing")
    print("share of the results missing with efSearch 100\n" + gone.round(3).to_string())


def single_queries():
    """How many queries get a better or a worse nDCG@10 than the old index gave them."""
    section("5.5 Single queries", "e7_per_query.csv.gz, e7_quora_per_query.csv.gz")
    q = read_all("e7_per_query.csv.gz")
    q = q.groupby([*PAIR, "query_id", "order", "strategy", "p"])["ndcg@10"].mean().unstack("p")
    plain = q.xs(("random", "dual_tail"), level=("order", "strategy"))
    recipe = q.xs(("demand", "tuned"), level=("order", "strategy"))
    for title, new in (("full rebuild", plain[1.0]), ("recipe, p = 0.4", recipe[0.4]), ("recipe, p = 1", recipe[1.0])):
        d = new - plain[0.0]
        up, down = (d > 1e-9).groupby(level=PAIR).mean(), (d < -1e-9).groupby(level=PAIR).mean()
        big = ("ada002", "fiqa", "te3large")
        print(f"{title}: {up.mean():.0%} better, {down.mean():.0%} worse (mean of {len(up)} pairs). "
              f"{'->'.join(big)}: {up[big]:.0%} and {down[big]:.0%}")


def cost():
    section("5.6 Memory and time", "e6_runs.csv, cost_*.csv, memory_*.csv, encode_ms.csv, e2_runs.csv")
    e = read_all("e6_runs.csv")
    e["smaller"] = e.groupby(["old_model", "dataset"]).code_bytes.transform("max") / e.code_bytes
    # 16x and so on is the code alone. PQ's codebook adds 7 bytes per document on FiQA and 1 on Quora
    e["codes"] = pd.cut(e.smaller, [0, 12, 20, 40, 80], labels=["bigger", "16x", "32x", "64x"])
    for d, g in e.groupby("dataset"):
        two = g[(g.codes == "16x") & (g.lines == 2)]["diff"]
        one = g[(g.codes == "32x") & (g.lines == 1) & (g.p == 0.8) & (g.strategy == "dual_tail")]
        print(f"{d}: 16x codes and two lines: {two.min():+.4f} at worst. 32x codes ({one.smaller.max():.0f}x with the "
              f"codebook) and one line, p = 0.8: {one['diff'].min():+.3f} to {one['diff'].max():+.3f}")
    print("re-ranking the finished index with 16x codes, minus the full rebuild")
    after = e[(e.codes == "16x") & (e.strategy == "rerank")]
    print(after[[*PAIR, "diff", "ci_low", "ci_high"]].round(4).to_string(index=False))
    for stem in ("fiqa_minilm_bge", "fiqa_ada002_te3large", "quora_minilm_bge"):
        out = results_dir(stem.split("_")[1])
        c, m = pd.read_csv(out / f"cost_{stem}.csv"), pd.read_csv(out / f"memory_{stem}.csv")
        c = c[(c.p == 0.5) | c.strategy.isin(["full_rebuild", "rerank"])]
        print(f"\n{stem}: ms per query, one core and side by side; bytes per doc at p = 1")
        print(c[["strategy", "p", "ms_one_core", "ms_parallel"]].round(2).to_string(index=False))
        print(m[m.p == 1][["setup", "bytes_per_doc"]].round().to_string(index=False))
    if (results_dir() / "encode_ms.csv").exists():
        print("\nencoding one query on the CPU")
        print(pd.read_csv(results_dir() / "encode_ms.csv").round(1).to_string(index=False))
    e = read("e2_runs.csv")
    e = e[(e.dataset == "fiqa") & (e.new_model == "te3large")]
    mixed, added = e.mixed_index_build_s, e.new_index_add_s
    print(f"\nfiqa -> te3large: rebuilding the mixed index takes {mixed.min():.0f} to {mixed.max():.0f} s, "
          f"adding to the new one {added.min():.0f} to {added.max():.0f} s")


def quora():
    section("5.7 Quora", "e5_quora_summary.csv, rrf_quora_runs.csv")
    s = read("e5_summary.csv", quora=True)
    s = s[s.order == "random"].pivot_table(index="p", columns="strategy", values="ndcg@10_mean").reset_index()
    s = s[s.p.isin(MID)].set_index("p", drop=False)
    for name in ("dual_tail", "dual_refz"):
        off = s[name] - line(s)
        print(f"{name}: at worst {off.min():+.4f} from the line ({100 * (off / line(s)).min():+.1f}%) and "
              f"{(s[name] - s.stale).min():+.4f} from the old index")
    r = read("rrf_runs.csv", quora=True).groupby(["p", "first"])["ndcg@10"].mean().unstack("first")
    r["best"] = np.where(r.index < 0.5, r.old, r.new)
    for rule in ("doc id", "new", "old", "best"):
        old, ideal = 100 * (r[rule] / s.stale - 1), 100 * (r[rule] / line(s) - 1)
        print(f"RRF, {rule} first: {old.max():.1f}% to {old.min():.1f}% against the old index, "
              f"{ideal.min():.1f}% against the line at worst")
    three = r[["doc id", "new", "old"]]
    print(f"the tie rule alone moves nDCG@10 by up to {(three.max(axis=1) - three.min(axis=1)).max():.3f}")
    print(f"with the best of the rules at every single stage, RRF is still below the old index at "
          f"{(three.max(axis=1) < s.stale).sum()} of {len(r)}")


def main():
    pd.set_option("display.width", 200)
    for part in (score_scales, drift_adapter, which_strategy, rrf_ties, hnsw, order, beating_the_line, last_checks,
                 single_queries, cost, quora):
        part()


if __name__ == "__main__":
    main()
