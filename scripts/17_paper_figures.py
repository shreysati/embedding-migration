"""Draws the paper's figures from the CSVs in results/.

    uv run python scripts/17_paper_figures.py

    paper_curves.png        E1: nDCG@10 gained or lost at every stage, all 12 dataset/model pairs, with
                            the straight line from the old index to the full rebuild
    paper_line_and_rrf.png  E1: how far each merge is from that line, and why RRF is below it: half of
                            its top 10 is always migrated docs, however few of them there are
    paper_reachability.png  RQ2: what HNSW misses in a mixed index is what its links don't lead to
    paper_order.png         E4: which ways of calibrating survive a re-embedding order that isn't random
    paper_when.png          E5, E7: which trick helps depends on how much better the new model is
    paper_recipe.png        E7: the whole recipe, with nothing changing for users until 20% is done
    paper_memory.png        E6: how small migrated docs' old vectors can get, and what they're worth later

RRF is drawn at its best, with ties going to the bigger side, once 19_rrf_ties.py has been run. Until
then its ties are broken by doc id.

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
from matplotlib.ticker import MaxNLocator  # noqa: E402

import _path  # noqa: F401, E402
from src.config import MIGRATIONS, MODELS, figures_dir, results_dir  # noqa: E402

DATASETS = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA", "quora": "Quora"}
ONE_COLUMN, FULL_WIDTH, RECIPE_WIDTH = 3.33, 7.0, 6.4

# one name, colour, marker and line style per strategy, the same in every figure and in the paper's text
LOOK = {
    "stale": ("old index", "#7A7A7A", "s", ":"),
    "dual_rrf": ("RRF at its best", "#4C72B0", "^", "--"),
    "query_adapter": ("query adapter", "#3F8F55", "D", "-."),
    "mixed_calibrated": ("mixed index", "#7B5AA6", "v", (0, (5, 1, 1, 1))),
    "dual_tail": ("tail calibration", "#C44E52", "o", "-"),
    "dual_fused": ("both models' scores", "#0F6F78", "P", "-"),
}
LINE = dict(color="black", lw=0.8, ls=(0, (4, 2)), zorder=1)      # the straight line
SWITCH_AT = 0.2      # when the recipe stops using the old index alone, as in 20_recipe.py
STAGE = "share re-embedded, $p$"


def set_style():
    # Arial or something shaped like it if there is one: matplotlib's own font is wide and crowds the panel titles
    fonts = [f for f in ("Arial", "Helvetica", "Liberation Sans") if f in get_font_names()] + ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": fonts,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.3, "ytick.labelsize": 7.3, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.titlelocation": "left", "legend.frameon": False, "lines.markersize": 3.2,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        # p in italics, as in the text, in the same font as everything else
        "mathtext.fontset": "custom", "mathtext.rm": fonts[0], "mathtext.it": f"{fonts[0]}:italic",
        **{f"mathtext.{kind}": fonts[0] for kind in ("bf", "cal", "sf", "tt")},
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
    return MODELS[model]["label"]


def pairs_in(df):
    """(old, new, dataset) for every pair in the data, in config order."""
    have = set(zip(df.old_model, df.new_model, df.dataset))
    return [(o, n, d) for o, news in MIGRATIONS.items() for n in news for d in DATASETS if (o, n, d) in have]


def plot(ax, x, y, strategy, **kw):
    text, color, marker, ls = LOOK[strategy]
    kw = {"lw": 1.6 if strategy in ("dual_tail", "dual_fused") else 1.0, "zorder": 3} | kw
    return ax.plot(x, y, color=color, marker=marker, ls=ls, label=text, mec="white", mew=0.3, **kw)


def shared_xlabel(fig, text, x=0.5, gap=4):
    """One x label for all panels, a few points under their tick labels."""
    fig.canvas.draw()
    lowest = min(ax.get_tightbbox().y0 for ax in fig.axes) - gap * fig.dpi / 72
    fig.text(x, lowest / fig.bbox.height, text, ha="center", va="top", fontsize=8)


def rrf_at_its_best():
    """RRF's mean nDCG@10 per pair and p with ties going to the bigger side. None if it hasn't been run."""
    r = read("rrf_runs.csv")
    if r is None:
        return None
    r = r[r["first"] == np.where(r.p < 0.5, "old", "new")]
    return r.groupby(["old_model", "new_model", "dataset", "p"])["ndcg@10"].mean()


def e1_means():
    """E1 averaged over seeds: one row per pair, strategy and p. Adapter strategies use Procrustes.

    ndcg_e1 is RRF as it was in E1, with ties broken by doc id.
    """
    s = read("e1_summary.csv")
    if s is None:
        return None
    s = s[s.adapter.fillna("-").isin(["-", "procrustes"])]
    s = s.rename(columns={"ndcg@10_mean": "ndcg", "top10_from_m_mean": "share"})
    s["ndcg_e1"], best = s.ndcg, rrf_at_its_best()
    if best is not None:
        rows = s.strategy == "dual_rrf"
        key = pd.MultiIndex.from_frame(s.loc[rows, ["old_model", "new_model", "dataset", "p"]])
        s.loc[rows, "ndcg"] = best.reindex(key).fillna(s[rows].set_axis(key).ndcg).to_numpy()
    return s


def curves():
    s = e1_means()
    if s is None:
        return None
    pairs = pairs_in(s)
    ncol = 6 if len(pairs) > 6 else len(pairs)
    nrow = int(np.ceil(len(pairs) / ncol))
    # one scale per row: from ada-002 nothing falls as far as from MiniLM
    fig, axes = plt.subplots(nrow, ncol, figsize=(FULL_WIDTH, 0.44 + 1.28 * nrow), sharex=True, sharey="row",
                             squeeze=False)
    limits = {"minilm": (-0.48, 0.16), "ada002": (-0.14, 0.125)}
    for ax, (old, new, d) in zip(axes.flat, pairs):
        g = s[(s.old_model == old) & (s.new_model == new) & (s.dataset == d)]
        ends = g[g.p == 0].set_index("strategy").ndcg
        gain = ends["full_rebuild"] - ends["stale"]
        for strat in ("dual_rrf", "query_adapter", "mixed_calibrated", "dual_tail"):
            h = g[(g.strategy == strat)].sort_values("p")
            plot(ax, h.p, h.ndcg - ends["stale"], strat)
        ax.plot([0, 1], [0, gain], **LINE | {"zorder": 5})     # on top, or the calibrated curve would hide it
        ax.axhline(0, color=LOOK["stale"][1], lw=0.6, zorder=0)
        ax.set_title(f"{DATASETS[d]}\n{label(old)} → {label(new)}", fontsize=7.3)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_ylim(limits[old])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    handles = axes[0, 0].get_lines()[:4] + [Line2D([], [], **LINE), Line2D([], [], color=LOOK["stale"][1], lw=0.6)]
    texts = [h.get_label() for h in handles[:4]] + ["straight line to the full rebuild", "old index (= 0)"]
    fig.supylabel("nDCG@10 minus the old index", fontsize=8, x=0.005)
    fig.tight_layout(rect=(-0.022, 0, 1, 1 - 0.36 / fig.get_figheight()), w_pad=0.6, h_pad=0.8)
    shared_xlabel(fig, "share of the corpus re-embedded, $p$", x=0.52)
    fig.legend(handles, texts, loc="upper center", ncol=3, bbox_to_anchor=(0.52, 1.0), columnspacing=1.6,
               handlelength=2.4)
    return fig


def line_and_rrf():
    s = e1_means()
    if s is None:
        return None
    fig, (left, right) = plt.subplots(1, 2, figsize=(ONE_COLUMN, 1.84))
    grid, ties_known = sorted(s.p.unique()), (s.ndcg != s.ndcg_e1).any()
    for strat in ("dual_rrf", "dual_tail"):
        off, share = [], []
        for old, new, d in pairs_in(s):
            g = s[(s.old_model == old) & (s.new_model == new) & (s.dataset == d)]
            t = g.pivot_table(index="p", columns="strategy", values="ndcg").loc[grid]
            line = t.stale + np.array(grid) * (t.full_rebuild - t.stale)
            off.append((t[strat] - line).to_numpy())
            share.append(g[g.strategy == strat].set_index("p").share.loc[grid].to_numpy())
        color = LOOK[strat][1]
        if strat == "dual_rrf" and ties_known:       # what it costs on top when ties go by doc id
            r = s[s.strategy == strat].groupby("p")[["ndcg", "ndcg_e1"]].mean().loc[grid]
            by_id = np.mean(off, axis=0) + (r.ndcg_e1 - r.ndcg).to_numpy()
            left.plot(grid, by_id, color=color, lw=1.0, ls=":", zorder=2)
        for ax, ys in ((left, off), (right, share)):
            inner = slice(None) if ax is left else slice(1, -1)      # at p = 0 and 1 there's only one list
            for y in ys:
                ax.plot(grid[inner], y[inner], color=color, lw=0.5, alpha=0.35, zorder=2)
            plot(ax, grid[inner], np.mean(ys, axis=0)[inner], strat)
    left.axhline(0, **LINE)
    right.plot([0, 1], [0, 1], **LINE)
    left.set_ylabel("nDCG@10 minus straight line")
    right.set_ylabel("migrated share of the top 10")
    left.text(0.5, 0.008, "tail calibration", color=LOOK["dual_tail"][1], ha="center", va="bottom", fontsize=7.5)
    blue = LOOK["dual_rrf"][1]
    if ties_known:
        both = [Line2D([], [], color=blue, marker="^", ls="--", lw=1.0, mec="white", mew=0.3),
                Line2D([], [], color=blue, ls=":", lw=1.0)]
        left.legend(both, ["RRF at its best", "RRF, ties by id"], loc="lower center", labelcolor=blue, fontsize=7.3,
                    handlelength=1.6, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.1)
    else:
        left.text(0.5, -0.158, "RRF", color=blue, ha="center", va="top", fontsize=7.5)
    right.text(0.03, 0.53, "RRF", color=LOOK["dual_rrf"][1], ha="left", va="bottom", fontsize=7.5)
    right.text(1.02, 0.26, "tail calibration", color=LOOK["dual_tail"][1], ha="right", va="top", fontsize=7.5)
    left.set_ylim(-0.185, 0.03)
    for ax in (left, right):
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xlabel(STAGE)
    fig.tight_layout(w_pad=1.0)
    return fig


def reachability():
    r = read("rq2_diagnosis.csv")
    if r is None:
        return None
    fig, (left, right) = plt.subplots(1, 2, figsize=(ONE_COLUMN, 1.86), gridspec_kw={"width_ratios": [1, 1.1]})
    groups = {"native": ("#0F6F78", "o", (8, -3)), "translated": ("#8A5A00", "s", (2, -17))}
    # left: the biggest corpus and the model where it happens, at the shortest candidate list
    low = r[r.ef_search == r.ef_search.min()]
    o, n, d = "minilm", "bge", "fiqa"
    for name, (color, marker, offset) in groups.items():
        g = low[(low.old_model == o) & (low.new_model == n) & (low.dataset == d) & (low.group == name)].sort_values("p")
        face = color if name == "native" else "white"
        left.plot(g.p, g.missed, color=color, marker=marker, lw=1.4, ms=3.6, mfc=face, mew=0.8)
        left.annotate(name, (g.p.iloc[0], g.missed.iloc[0]), xytext=offset, textcoords="offset points", color=color,
                      fontsize=7.5)
        h = r[r.group == name]
        right.scatter(h.cut_off, h.missed, s=11, marker=marker, facecolor=face, edgecolor=color, lw=0.7, zorder=3,
                      clip_on=False)
    left.set_title(f"{DATASETS.get(d, d)}, {label(o)} → {label(n)}", fontsize=7.5)
    left.set_xlabel(STAGE)
    left.set_ylabel("share missed by HNSW")
    left.set_xlim(0, 0.65)
    left.set_xticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
    left.set_ylim(bottom=0)
    end = max(0.005, 1.15 * max(r.cut_off.max(), r.missed.max()))
    right.plot([0, end], [0, end], **LINE)
    # square-root axes: most values are tiny, and some are 0
    right.set_xscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0)), np.square))
    right.set_yscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0)), np.square))
    ticks = [t for t in (0, 0.01, 0.05, 0.1, 0.2, 0.3) if t <= end]
    right.set_xticks(ticks, [f"{t:g}" for t in ticks])
    right.set_yticks(ticks, [f"{t:g}" for t in ticks])
    right.set_xlim(-0.00005, end)
    right.set_ylim(-0.00005, end)
    right.set_title("all 12 BEIR migrations", fontsize=7.5)
    right.set_xlabel("share cut off in the graph")
    right.set_ylabel("share missed by HNSW")
    fig.tight_layout(w_pad=0.9)
    return fig


def order():
    t = read("e4_tests.csv")
    if t is None:
        return None
    orders = [("random", "random order"), ("coverage", "coverage-first"), ("clusters", "topic by topic")]
    methods = [("dual_tail_unpaired", "no shared\ndocuments"), ("dual_refz", "reference set,\nz-scores"),
               ("dual_tail_ref", "reference set,\ntail line")]
    color = "#4A4A4A"
    fig, axes = plt.subplots(1, 3, figsize=(ONE_COLUMN, 1.6), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes, orders):
        for row, (method, _) in enumerate(methods):
            g = t[(t.order == key) & (t.strategy == method)].sort_values("auc_diff_vs_dual_tail")
            x = g.auc_diff_vs_dual_tail.to_numpy()
            y = row + (np.linspace(-0.26, 0.26, len(x)) if len(x) > 1 else np.zeros(1))
            sig = g.significant.to_numpy(dtype=bool)
            ax.scatter(x[~sig], y[~sig], s=9, facecolor="white", edgecolor=color, lw=0.7, zorder=3)
            ax.scatter(x[sig], y[sig], s=9, color=color, lw=0.7, zorder=3)
            ax.plot([np.median(x)] * 2, [row - 0.34, row + 0.34], color=color, lw=1.4, zorder=2)
        ax.axvline(0, color=LOOK["dual_tail"][1], lw=1.0, zorder=1)
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks([-0.03, -0.02, -0.01, 0], ["\N{MINUS SIGN}0.03", "", "", "0"])
        ax.set_xlim(-0.035, 0.007)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(methods)), [m[1] for m in methods])
    axes[0].set_ylim(len(methods) - 0.45, -0.55)       # the first method on top
    handles = [Line2D([], [], ls="", marker="o", ms=3.2, color=color),
               Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec=color, mew=0.7),
               Line2D([], [], ls="", marker="|", ms=7, mew=1.4, color=color)]
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.92))
    shared_xlabel(fig, "AUC difference from tail calibration", x=0.62)
    fig.legend(handles, ["significant", "not significant", "median"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.62, 1.02), columnspacing=1.2, handletextpad=0.2, handlelength=1.3)
    return fig


def recipe():
    """What each piece of E7's recipe adds, on the biggest BEIR dataset and on Quora."""
    found = [x for x in (read("e7_runs.csv"), read("e7_quora_runs.csv")) if x is not None]
    if not found:
        return None
    r = pd.concat(found, ignore_index=True)
    r = r.groupby(["old_model", "new_model", "dataset", "order", "strategy", "p"])["ndcg@10"].mean()
    shown = [k for k in (("minilm", "bge", "fiqa"), ("minilm", "mpnet", "fiqa"), ("ada002", "te3large", "fiqa"),
                         ("minilm", "bge", "quora")) if k in r.index.droplevel(["order", "strategy", "p"])]
    if not shown:
        return None
    fig, axes = plt.subplots(1, len(shown), figsize=(RECIPE_WIDTH * len(shown) / 4, 1.54), sharex=True, squeeze=False)
    red, teal = LOOK["dual_tail"][1], LOOK["dual_fused"][1]
    for ax, (o, n, d) in zip(axes[0], shown):
        g = r.loc[o, n, d]
        calibrated, popular, whole = (g.loc[k] for k in (("random", "dual_tail"), ("demand", "dual_tail"),
                                                         ("demand", "tuned")))
        old_index, gain = calibrated[0.0], calibrated[1.0] - calibrated[0.0]
        whole = whole.where(whole.index >= SWITCH_AT, old_index)       # nothing changes for users before that
        ax.axhline(0, color=LOOK["stale"][1], lw=0.6, zorder=0)
        ax.axhline(gain, color="black", lw=0.8, zorder=1)
        ax.plot([0, 1], [0, gain], **LINE)
        ax.plot(calibrated.index, calibrated - old_index, color=red, marker="o", lw=1.1, mec="white", mew=0.3, zorder=3)
        ax.plot(popular.index, popular - old_index, color=red, marker="o", lw=1.1, ls=(0, (1, 1.2)), mfc="white",
                mew=0.7, zorder=4)
        ax.plot(whole.index, whole - old_index, color=teal, marker="P", lw=1.8, ms=4.4, mec="white", mew=0.4, zorder=5)
        ax.set_title(f"{DATASETS[d]}\n{label(o)} → {label(n)}", fontsize=7.3)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.margins(y=0.08)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        if d == "quora":       # the two flat lines are named once, on the lines themselves
            ax.annotate("full rebuild", (0, gain), xytext=(0, 1.5), textcoords="offset points", fontsize=7)
            ax.annotate("old index", (1, 0), xytext=(0, -2), textcoords="offset points", fontsize=7, ha="right",
                        va="top", color="#5F5F5F")
    handles = [Line2D([], [], color=teal, marker="P", ms=4.4, lw=1.8, mec="white", mew=0.4),
               Line2D([], [], color=red, marker="o", ms=3.2, lw=1.1, ls=(0, (1, 1.2)), mfc="white", mew=0.7),
               Line2D([], [], color=red, marker="o", ms=3.2, lw=1.1), Line2D([], [], **LINE)]
    axes[0, 0].set_ylabel("nDCG@10 minus\nthe old index")
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.6)
    shared_xlabel(fig, "share of the corpus re-embedded, $p$", x=0.52)
    fig.legend(handles, ["the recipe", "tail calibration, popular-first", "tail calibration, random order",
                         "straight line"], loc="upper center", ncol=4, bbox_to_anchor=(0.52, 1.02),
               columnspacing=1.8, handlelength=2.0, handletextpad=0.5)
    return fig


def when_it_helps():
    ends, tests, tuned = read("e5_ends.csv"), read("e5_tests.csv"), read("e7_ends.csv")
    if ends is None or tests is None:
        return None
    keys = ["old_model", "new_model", "dataset"]
    gain = (ends.full_rebuild - ends.stale).set_axis(pd.MultiIndex.from_frame(ends[keys]))
    order = tests[tests.comparison == "demand vs random, dual_tail"]
    marks = {"scifact": "o", "nfcorpus": "s", "fiqa": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(ONE_COLUMN, 1.85), sharex=True)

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
    for ax, title in zip(axes, ("both models' scores", "popular-first")):
        ax.axhline(0, color="black", lw=0.6, zorder=1)
        ax.set_title(title, fontsize=7.5)
        ax.margins(0.1)
        ax.set_xticks([0, 0.05, 0.1], ["0", "0.05", "0.1"])
    axes[0].set_ylabel("nDCG@10 minus full rebuild")
    axes[1].set_ylabel("AUC minus random order")
    handles = [Line2D([], [], ls="", marker=m, ms=3.8, mfc="white", mec="#555555", mew=0.8) for m in marks.values()]
    texts = [DATASETS[d] for d in marks]
    if tuned is not None:
        handles.append(Line2D([], [], ls="", marker="_", ms=6, mew=1.4, color="#C27C0E"))
        texts.append("chosen weight")
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
    shared_xlabel(fig, "gain from the upgrade: rebuild minus old index, nDCG@10", x=0.53)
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
    # these lines are migrations, not strategies, so they get colours of their own
    shades = {("mpnet", "fiqa"): "#222222", ("bge", "fiqa"): "#B0307F", ("bge", "quora"): "#D070AE",
              ("te3small", "fiqa"): "#C9780A", ("te3large", "fiqa"): "#7A4300"}
    stages = sorted(r[r.strategy == "dual_tail"].p.unique())
    mid = stages[len(stages) // 2]
    fig, (left, right) = plt.subplots(1, 2, figsize=(ONE_COLUMN, 2.22))
    for i, (o, n, d) in enumerate(pairs):
        g = r[(r.old_model == o) & (r.new_model == n) & (r.dataset == d)]
        color = shades.get((n, d), "#555555")
        style = dict(color=color, marker=marks[i], ms=3.2, lw=1.1)
        during = g[(g.strategy == "dual_tail") & (g.p == mid)]
        same = during[during.codec == "float32"]
        for lines, ls, mfc in ((1, ":", "white"), (2, "-", color)):
            h = pd.concat([same, during[during.lines == lines]]).drop_duplicates("codec").sort_values("smaller")
            left.plot(h.smaller, h["diff"], ls=ls, mfc=mfc, **style)
        after = g[g.strategy == "rerank"].sort_values("smaller")
        x = after.smaller * 1.05 ** (i - (len(pairs) - 1) / 2)       # side by side, so the intervals can be read
        right.errorbar(x, after["diff"], yerr=[after["diff"] - after.ci_low, after.ci_high - after["diff"]],
                       elinewidth=0.7, **style)
    for ax, title in ((left, f"during, $p$ = {mid:g}"), (right, "after, as a re-ranker")):
        ax.axhline(0, color="black", lw=0.6, zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
        ax.set_title(title)
        ax.set_xlabel("old vectors, times smaller")
    right.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    left.set_ylabel("nDCG@10 minus full vectors", fontsize=7.5)
    right.set_ylabel("nDCG@10 minus full rebuild", fontsize=7.5)
    handles = [Line2D([], [], color=shades.get((n, d), "#555555"), marker=marks[i], lw=1.1, ms=3.2)
               for i, (_, n, d) in enumerate(pairs)]
    handles += [Line2D([], [], color="#555555", lw=1.1), Line2D([], [], color="#555555", lw=1.1, ls=":")]
    texts = [f"{DATASETS.get(d, d)}, {label(o)} → {label(n)}" for o, n, d in pairs]
    rows = int(np.ceil(len(handles) / 2))
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 1 - (0.13 * rows + 0.02) / fig.get_figheight()))
    fig.legend(handles, texts + ["two calibration lines", "one calibration line"], loc="upper center", ncol=2,
               bbox_to_anchor=(0.53, 1.02), columnspacing=0.9, handlelength=1.6, handletextpad=0.5, labelspacing=0.25,
               fontsize=7.3)
    return fig


FIGURES = {"paper_curves": curves, "paper_line_and_rrf": line_and_rrf, "paper_reachability": reachability,
           "paper_order": order, "paper_when": when_it_helps, "paper_recipe": recipe, "paper_memory": memory}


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
