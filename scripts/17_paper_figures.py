"""Draws the paper's figures from the CSVs in results/.

    uv run python scripts/17_paper_figures.py

    paper_curves.png        E1: nDCG@10 gained or lost at every stage, all 12 dataset/model pairs, with
                            the straight line from the old index to the full rebuild
    paper_line_and_rrf.png  E1: how far each merge is from that line, and why RRF is below it: half of
                            its top 10 is always migrated docs, however few of them there are
    paper_reachability.png  RQ2: what HNSW misses in a mixed index is what its links don't lead to
    paper_order.png         E4: which ways of calibrating survive a re-embedding order that isn't random
    paper_both_models.png   E5: ranking migrated docs by both models' scores, against the full rebuild
    paper_when.png          E5, E7: which trick helps depends on how much better the new model is
    paper_memory.png        E6: how small migrated docs' old vectors can get, and what they're worth later

Both migrations go into the same figures. A figure whose CSVs aren't there yet is skipped.
Sizes are for an ACM two-column page: 7.0 in across both columns, 3.33 in for one.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.font_manager import get_font_names  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import _path  # noqa: F401, E402
from src.config import MIGRATIONS, MODELS, figures_dir, results_dir  # noqa: E402

DATASETS = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA", "quora": "Quora"}
ONE_COLUMN, FULL_WIDTH = 3.33, 7.0

# one colour, marker and line style per strategy, the same in every figure
LOOK = {
    "stale": ("old index only", "#7A7A7A", "s", ":"),
    "dual_rrf": ("two indexes, RRF", "#4C72B0", "^", "--"),
    "query_adapter": ("query adapter", "#3F8F55", "D", "-."),
    "mixed_calibrated": ("one mixed index", "#7B5AA6", "v", (0, (5, 1, 1, 1))),
    "dual_tail": ("two indexes, calibrated", "#C44E52", "o", "-"),
    "dual_fused": ("calibrated, both models' scores", "#0F6F78", "P", "-"),
}
LINE = dict(color="black", lw=0.8, ls=(0, (4, 2)), zorder=1)      # the straight line


def set_style():
    # Arial or something shaped like it if there is one: matplotlib's own font is wide and crowds the panel titles
    fonts = [f for f in ("Arial", "Helvetica", "Liberation Sans") if f in get_font_names()] + ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": fonts,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.titlelocation": "left", "legend.frameon": False, "lines.markersize": 3.2,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def read(name):
    """One CSV from both migrations' result folders, with an old_model column. None if neither has it."""
    found = []
    for old in MIGRATIONS:
        path = results_dir(old) / name
        if path.exists():
            found.append(pd.read_csv(path).assign(old_model=old))
    return pd.concat(found, ignore_index=True) if found else None


def label(model):
    return MODELS[model]["label"].replace("bge-small", "bge")


def pairs_in(df):
    """(old, new, dataset) for every pair in the data, in config order."""
    have = set(zip(df.old_model, df.new_model, df.dataset))
    return [(o, n, d) for o, news in MIGRATIONS.items() for n in news for d in DATASETS if (o, n, d) in have]


def plot(ax, x, y, strategy, **kw):
    text, color, marker, ls = LOOK[strategy]
    kw = {"lw": 1.6 if strategy in ("dual_tail", "dual_fused") else 1.0, "zorder": 3} | kw
    return ax.plot(x, y, color=color, marker=marker, ls=ls, label=text, mec="white", mew=0.3, **kw)


def e1_means():
    """E1 averaged over seeds: one row per pair, strategy and p. Adapter strategies use Procrustes."""
    s = read("e1_summary.csv")
    if s is None:
        return None
    s = s[s.adapter.fillna("-").isin(["-", "procrustes"])]
    return s.rename(columns={"ndcg@10_mean": "ndcg", "top10_from_m_mean": "share"})


def curves():
    s = e1_means()
    if s is None:
        return None
    pairs = pairs_in(s)
    ncol = 6 if len(pairs) > 6 else len(pairs)
    nrow = int(np.ceil(len(pairs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(FULL_WIDTH, 0.55 + 1.45 * nrow), sharex=True, sharey=True,
                             squeeze=False)
    for ax, (old, new, d) in zip(axes.flat, pairs):
        g = s[(s.old_model == old) & (s.new_model == new) & (s.dataset == d)]
        ends = g[g.p == 0].set_index("strategy").ndcg
        gain = ends["full_rebuild"] - ends["stale"]
        for strat in ("dual_rrf", "query_adapter", "mixed_calibrated", "dual_tail"):
            h = g[(g.strategy == strat)].sort_values("p")
            plot(ax, h.p, h.ndcg - ends["stale"], strat)
        ax.plot([0, 1], [0, gain], **LINE | {"zorder": 5})     # on top, or the calibrated curve would hide it
        ax.axhline(0, color=LOOK["stale"][1], lw=0.6, zorder=0)
        ax.set_title(f"{DATASETS[d]}\n{label(old)} → {label(new)}", fontsize=7)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_ylim(-0.48, 0.16)
    handles = axes[0, 0].get_lines()[:4] + [Line2D([], [], **LINE), Line2D([], [], color=LOOK["stale"][1], lw=0.6)]
    texts = [h.get_label() for h in handles[:4]] + ["straight line to the full rebuild", "old index only (= 0)"]
    fig.supxlabel("share of the corpus re-embedded, p", fontsize=8, y=0.02)
    fig.supylabel("nDCG@10 minus the old index", fontsize=8, x=0.005)
    fig.tight_layout(rect=(0.005, -0.02, 1, 1 - 0.36 / fig.get_figheight()), w_pad=0.6, h_pad=0.8)
    fig.legend(handles, texts, loc="upper center", ncol=3, bbox_to_anchor=(0.52, 1.0), columnspacing=1.6,
               handlelength=2.4)
    return fig


def line_and_rrf():
    s = e1_means()
    if s is None:
        return None
    fig, (left, right) = plt.subplots(1, 2, figsize=(ONE_COLUMN, 1.95))
    grid = sorted(s.p.unique())
    for strat in ("dual_rrf", "dual_tail"):
        off, share = [], []
        for old, new, d in pairs_in(s):
            g = s[(s.old_model == old) & (s.new_model == new) & (s.dataset == d)]
            t = g.pivot_table(index="p", columns="strategy", values="ndcg").loc[grid]
            line = t.stale + np.array(grid) * (t.full_rebuild - t.stale)
            off.append((t[strat] - line).to_numpy())
            share.append(g[g.strategy == strat].set_index("p").share.loc[grid].to_numpy())
        color = LOOK[strat][1]
        for ax, ys in ((left, off), (right, share)):
            inner = slice(None) if ax is left else slice(1, -1)      # at p = 0 and 1 there's only one list
            for y in ys:
                ax.plot(grid[inner], y[inner], color=color, lw=0.5, alpha=0.35, zorder=2)
            plot(ax, grid[inner], np.mean(ys, axis=0)[inner], strat)
    left.axhline(0, **LINE)
    right.plot([0, 1], [0, 1], **LINE)
    left.set_ylabel("nDCG@10 minus the line")
    right.set_ylabel("migrated docs in the top 10")
    left.text(0.5, 0.008, "calibrated", color=LOOK["dual_tail"][1], ha="center", va="bottom", fontsize=7.5)
    left.text(0.5, -0.158, "RRF", color=LOOK["dual_rrf"][1], ha="center", va="top", fontsize=7.5)
    right.text(0.03, 0.53, "RRF", color=LOOK["dual_rrf"][1], ha="left", va="bottom", fontsize=7.5)
    right.text(1.0, 0.36, "calibrated", color=LOOK["dual_tail"][1], ha="right", va="top", fontsize=7.5)
    left.set_ylim(-0.185, 0.03)
    for ax in (left, right):
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xlabel("share re-embedded, p")
    fig.tight_layout(w_pad=1.0)
    return fig


def reachability():
    r = read("rq2_diagnosis.csv")
    if r is None:
        return None
    fig, (left, right) = plt.subplots(1, 2, figsize=(ONE_COLUMN, 2.0), gridspec_kw={"width_ratios": [1, 1.1]})
    groups = {"native": ("#0F6F78", "o", (8, -3)), "translated": ("#8A5A00", "s", (2, -11))}
    # left: the pair where the gap is widest, at the shortest candidate list
    low = r[r.ef_search == r.ef_search.min()]
    gap = low.pivot(index=["old_model", "new_model", "dataset", "p"], columns="group", values="missed")
    o, n, d, _ = (gap.native - gap.translated).idxmax()
    for name, (color, marker, offset) in groups.items():
        g = low[(low.old_model == o) & (low.new_model == n) & (low.dataset == d) & (low.group == name)].sort_values("p")
        left.plot(g.p, g.missed, color=color, marker=marker, lw=1.4, ms=3.6)
        left.annotate(name, (g.p.iloc[0], g.missed.iloc[0]), xytext=offset, textcoords="offset points", color=color,
                      fontsize=7.5)
        h = r[r.group == name]
        right.scatter(h.cut_off, h.missed, s=11, marker=marker, facecolor=color if name == "native" else "white",
                      edgecolor=color, lw=0.7, zorder=3)
    left.set_title(f"{DATASETS.get(d, d)}, {label(o)} → {label(n)}", fontsize=7.5)
    left.set_xlabel("share re-embedded, p")
    left.set_ylabel("missed by HNSW")
    left.set_xlim(0, 0.65)
    left.set_ylim(bottom=0)
    end = max(0.005, 1.15 * max(r.cut_off.max(), r.missed.max()))
    right.plot([0, end], [0, end], **LINE)
    # square-root axes: most values are tiny, and some are 0
    right.set_xscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0)), np.square))
    right.set_yscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0)), np.square))
    ticks = [t for t in (0, 0.002, 0.01, 0.05, 0.1, 0.2, 0.3) if t <= end]
    right.set_xticks(ticks, [f"{t:g}" for t in ticks])
    right.set_yticks(ticks, [f"{t:g}" for t in ticks])
    right.set_xlim(-0.00005, end)
    right.set_ylim(-0.00005, end)
    right.set_title("all pairs and stages", fontsize=7.5)
    right.set_xlabel("cut off in the graph")
    right.set_ylabel("missed by HNSW")
    fig.tight_layout(w_pad=0.9)
    return fig


def order():
    t = read("e4_tests.csv")
    if t is None:
        return None
    orders = [("random", "random order"), ("coverage", "coverage-first"), ("clusters", "topic by topic")]
    methods = [("dual_tail_unpaired", "no shared\ndocs"), ("dual_refz", "bought,\nz-score"),
               ("dual_tail_ref", "bought,\ntail line")]
    fig, axes = plt.subplots(1, 3, figsize=(ONE_COLUMN, 2.0), sharey=True)
    for ax, (key, title) in zip(axes, orders):
        for x, (method, _) in enumerate(methods):
            g = t[(t.order == key) & (t.strategy == method)].sort_values("auc_diff_vs_dual_tail")
            y = g.auc_diff_vs_dual_tail.to_numpy()
            spread = np.linspace(-0.26, 0.26, len(y)) if len(y) > 1 else np.zeros(1)
            sig = g.significant.to_numpy(dtype=bool)
            color = "#8A5A00" if method == "dual_tail_unpaired" else "#4A4A4A"
            ax.scatter(x + spread[~sig], y[~sig], s=9, facecolor="white", edgecolor=color, lw=0.7, zorder=3)
            ax.scatter(x + spread[sig], y[sig], s=9, color=color, lw=0.7, zorder=3)
            ax.plot([x - 0.3, x + 0.3], [np.median(y)] * 2, color=color, lw=1.4, zorder=2)
        ax.axhline(0, color=LOOK["dual_tail"][1], lw=1.0, zorder=1)
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks(range(len(methods)), [m[1] for m in methods], rotation=90, fontsize=7)
        ax.set_xlim(-0.55, len(methods) - 0.45)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("AUC minus calibrating\non the migrated docs")
    handles = [Line2D([], [], ls="", marker="o", ms=3.2, color="#4A4A4A"),
               Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec="#4A4A4A", mew=0.7),
               Line2D([], [], color="#4A4A4A", lw=1.4)]
    fig.tight_layout(w_pad=0.5, rect=(0, 0, 1, 0.93))
    fig.legend(handles, ["p < 0.05", "not significant", "median of 12 pairs"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.55, 1.0), columnspacing=1.2, handletextpad=0.3, handlelength=1.3)
    return fig


def both_models(tag=""):
    ends, s = read(f"e5_{tag}ends.csv"), read(f"e5_{tag}summary.csv")
    if ends is None or s is None:
        return None
    pairs = pairs_in(ends)
    ends = ends.set_index(["old_model", "new_model", "dataset"])
    # the curves shown: where the upgrade gains the least and where it gains the most
    gain = ends.full_rebuild - ends.stale
    shown = [gain.idxmin(), gain.idxmax()] if len(pairs) > 1 else [pairs[0]]
    fig, axes = plt.subplots(1, 1 + len(shown), figsize=(FULL_WIDTH, 0.85 + 0.15 * max(len(pairs), 9)),
                             gridspec_kw={"width_ratios": [1.15] + [1] * len(shown)})
    ax = axes[0]
    for y, key in enumerate(reversed(pairs)):
        r = ends.loc[key]
        ax.plot([min(r.stale, r.full_rebuild, r.both), max(r.stale, r.full_rebuild, r.both)], [y, y],
                color="#C8C8C8", lw=1.0, zorder=1)
        ax.scatter(r.stale, y, marker="s", s=13, color=LOOK["stale"][1], zorder=2)
        ax.scatter(r.full_rebuild, y, marker="|", s=48, color="black", lw=1.4, zorder=3)
        ax.scatter(r.both, y, marker="P", s=24, zorder=4, lw=0.7, edgecolor=LOOK["dual_fused"][1],
                   facecolor=LOOK["dual_fused"][1] if r.significant else "white")
    ax.set_yticks(range(len(pairs)), [f"{DATASETS.get(d, d)}, {label(o)} → {label(n)}" for o, n, d in reversed(pairs)],
                  fontsize=6.5 if len(pairs) > 9 else 7)
    ax.set_ylim(-0.6, len(pairs) - 0.4)
    ax.margins(x=0.06)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("nDCG@10")
    ax.set_title("every document re-embedded")
    for ax, (o, n, d) in zip(axes[1:], shown):
        g = s[(s.old_model == o) & (s.new_model == n) & (s.dataset == d)]
        r = ends.loc[(o, n, d)]
        ax.plot([0, 1], [r.stale, r.full_rebuild], **LINE)
        ax.axhline(r.full_rebuild, color="black", lw=0.6, zorder=1)
        for strat in ("dual_tail", "dual_fused"):
            for policy, ls, mfc in (("random", "-", None), ("demand", ":", "white")):
                h = g[(g.strategy == strat) & (g.order == policy)].sort_values("p")
                if len(h):
                    color = LOOK[strat][1]
                    ax.plot(h.p, h["ndcg@10_mean"], color=color, ls=ls, marker=LOOK[strat][2], lw=1.4,
                            mfc=mfc or color, mec=color, mew=0.6, ms=3.4, zorder=3 if policy == "random" else 4)
        ax.set_title(f"{DATASETS.get(d, d)}, {label(o)} → {label(n)}")
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xlabel("share re-embedded, p")
        ax.margins(y=0.08)
    axes[1].set_ylabel("nDCG@10")
    handles = [Line2D([], [], ls="", marker="s", ms=3.6, color=LOOK["stale"][1]),
               Line2D([], [], color="black", lw=0.9),
               Line2D([], [], color=LOOK["dual_fused"][1], marker="P", ms=4.2, lw=1.4),
               Line2D([], [], color=LOOK["dual_tail"][1], marker="o", ms=3.4, lw=1.4),
               Line2D([], [], color="#555555", marker="o", mfc="white", ms=3.4, lw=1.4, ls=":"),
               Line2D([], [], **LINE)]
    fig.tight_layout(w_pad=0.9, rect=(0, 0.2 / fig.get_figheight(), 1, 1))
    fig.legend(handles, ["old index only", "full rebuild", "both models' scores", "calibrated", "demand order",
                         "straight line"], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=6, columnspacing=1.3,
               handlelength=2.0, handletextpad=0.5)
    return fig


def when_it_helps():
    ends, tests, tuned = read("e5_ends.csv"), read("e5_tests.csv"), read("e7_ends.csv")
    if ends is None or tests is None:
        return None
    keys = ["old_model", "new_model", "dataset"]
    gain = (ends.full_rebuild - ends.stale).set_axis(pd.MultiIndex.from_frame(ends[keys]))
    order = tests[tests.comparison == "demand vs random, dual_tail"]
    marks = {"scifact": "o", "nfcorpus": "s", "fiqa": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(ONE_COLUMN, 2.2), sharex=True)

    def dots(ax, t, color):
        for r in t.itertuples():
            ax.scatter(gain[r.old_model, r.new_model, r.dataset], r.mean_diff, marker=marks[r.dataset], s=16, lw=0.8,
                       edgecolor=color, facecolor=color if r.significant else "white", zorder=3)

    dots(axes[0], ends[ends.dataset.isin(marks)], LOOK["dual_fused"][1])
    if tuned is not None:
        t = tuned[tuned.dataset.isin(marks)]
        for r in t.itertuples():
            axes[0].scatter(gain[r.old_model, r.new_model, r.dataset], r.mean_diff, marker="_", s=36, lw=1.4,
                            color="#C27C0E", zorder=4)
    dots(axes[1], order[order.dataset.isin(marks)], LOOK["dual_tail"][1])
    for ax, title in zip(axes, ("scoring with both models", "popular documents first")):
        ax.axhline(0, color="black", lw=0.6, zorder=1)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("gain from the upgrade")
        ax.margins(0.1)
    axes[0].set_ylabel("nDCG@10 minus full rebuild")
    axes[1].set_ylabel("AUC minus random order")
    handles = [Line2D([], [], ls="", marker=m, ms=3.8, mfc="white", mec="#555555", mew=0.8) for m in marks.values()]
    texts = [DATASETS[d] for d in marks]
    if tuned is not None:
        handles.append(Line2D([], [], ls="", marker="_", ms=6, mew=1.4, color="#C27C0E"))
        texts.append("tuned weight")
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
    fig.legend(handles, texts, loc="upper center", ncol=len(texts), bbox_to_anchor=(0.53, 1.0), columnspacing=1.0,
               handletextpad=0.2)
    return fig


def memory():
    found = [x for x in (read("e6_runs.csv"), read("e6_quora_runs.csv")) if x is not None]
    if not found:
        return None
    r = pd.concat(found, ignore_index=True)
    r["smaller"] = r.groupby(["old_model", "dataset"]).code_bytes.transform("max") / r.code_bytes
    pairs = pairs_in(r)
    marks = ["o", "s", "^", "D", "v", "P"]
    shades = ["#0F6F78", "#C44E52", "#4C72B0", "#8A5A00", "#7B5AA6", "#3F8F55"]
    stages = sorted(r[r.strategy == "dual_tail"].p.unique())
    mid = stages[len(stages) // 2]
    fig, (left, right) = plt.subplots(1, 2, figsize=(ONE_COLUMN, 2.35))
    for i, (o, n, d) in enumerate(pairs):
        g = r[(r.old_model == o) & (r.new_model == n) & (r.dataset == d)]
        style = dict(color=shades[i], marker=marks[i], ms=3.2, lw=1.1)
        during = g[(g.strategy == "dual_tail") & (g.p == mid)]
        same = during[during.codec == "float32"]
        for lines, ls, mfc in ((1, ":", "white"), (2, "-", shades[i])):
            h = pd.concat([same, during[during.lines == lines]]).drop_duplicates("codec").sort_values("smaller")
            left.plot(h.smaller, h["diff"], ls=ls, mfc=mfc, **style)
        after = g[g.strategy == "rerank"].sort_values("smaller")
        x = after.smaller * 1.05 ** (i - (len(pairs) - 1) / 2)       # side by side, so the intervals can be read
        right.errorbar(x, after["diff"], yerr=[after["diff"] - after.ci_low, after.ci_high - after["diff"]],
                       elinewidth=0.7, **style)
    for ax, title in ((left, f"during, p = {mid:g}"), (right, "after, as a re-ranker")):
        ax.axhline(0, color="black", lw=0.6, zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
        ax.set_title(title)
        ax.set_xlabel("old vectors, times smaller")
    left.set_ylabel("nDCG@10 minus full precision")
    right.set_ylabel("nDCG@10 minus full rebuild")
    handles = [Line2D([], [], color=shades[i], marker=marks[i], lw=1.1, ms=3.2) for i in range(len(pairs))]
    handles += [Line2D([], [], color="#555555", lw=1.1), Line2D([], [], color="#555555", lw=1.1, ls=":")]
    texts = [f"{DATASETS.get(d, d)}, {label(o)} → {label(n)}" for o, n, d in pairs]
    rows = int(np.ceil(len(handles) / 2))
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 1 - (0.13 * rows + 0.02) / fig.get_figheight()))
    fig.legend(handles, texts + ["calibrated twice", "calibrated once"], loc="upper center", ncol=2,
               bbox_to_anchor=(0.53, 1.02), columnspacing=1.2, handlelength=2.0, labelspacing=0.25)
    return fig


FIGURES = {"paper_curves": curves, "paper_line_and_rrf": line_and_rrf, "paper_reachability": reachability,
           "paper_order": order, "paper_both_models": both_models, "paper_when": when_it_helps,
           "paper_memory": memory}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+", default=list(FIGURES), choices=list(FIGURES))
    args = p.parse_args()
    set_style()
    out = figures_dir()
    out.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        fig = FIGURES[name]()
        if fig is None:
            print(f"{name}: no results yet, skipped")
            continue
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        print(f"Saved {out / name}.png")


if __name__ == "__main__":
    main()
