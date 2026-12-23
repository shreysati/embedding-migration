"""Plots E1, one panel per dataset and new model.

    uv run python scripts/06_plot_e1.py                      # adapters = procrustes
    uv run python scripts/06_plot_e1.py --adapter mlp

Reads results/e1_summary.csv and saves two figures in figures/, sized for the full text
width of an ACM paper (7 in):

    e1_quality_vs_p_<adapter>.png   nDCG@10 relative to full rebuild at each stage
    e1_bias_vs_p_<adapter>.png      share of the top 10 that are migrated docs; an
                                    unbiased strategy sits on the diagonal (share = p)

Datasets missing from the CSV are skipped, so this works on partial runs too.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import _path  # noqa: F401, E402
from src.config import MIGRATIONS, MODELS, figures_dir, results_dir  # noqa: E402

DATASETS = [("scifact", "SciFact"), ("nfcorpus", "NFCorpus"), ("fiqa", "FiQA")]
ADAPTED = ("query_adapter", "mixed", "mixed_calibrated")   # these have one row per adapter

# (strategy, label, colour, marker, line style). The tail-calibrated dual index is the one to look
# at, so it gets the strong colour; the other strategies are muted.
STYLE = {
    "stale": ("stale (old model only)", "#8A8A8A", "s", ":"),
    "dual_rrf": ("two indexes + RRF", "#4C72B0", "^", "--"),
    "query_adapter": ("query adapter", "#55A868", "D", "-."),
    "mixed": ("mixed index", "#A99BCB", "v", (0, (5, 1, 1, 1))),
    "mixed_calibrated": ("mixed index, calibrated", "#5B3C88", "v", "-"),
    "dual_calibrated": ("two indexes, mean/spread calibrated", "#DD8452", "P", "--"),
    "dual_tail": ("two indexes, tail calibrated", "#C44E52", "o", "-"),
}
QUALITY = ["stale", "dual_rrf", "query_adapter", "mixed_calibrated", "dual_calibrated", "dual_tail"]
BIAS = ["dual_rrf", "mixed", "mixed_calibrated", "dual_calibrated", "dual_tail"]


def rows(s, ds, model, strat, adapter):
    ad = adapter if strat in ADAPTED else "-"
    return s[(s.dataset == ds) & (s.new_model == model) & (s.strategy == strat) & (s.adapter == ad)].sort_values("p")


def grid(datasets, pairs):
    fig, axes = plt.subplots(len(pairs), len(datasets), figsize=(7.0, 1.2 + 1.7 * len(pairs)),
                             sharex=True, sharey=True, squeeze=False)
    for r, (_, model_label) in enumerate(pairs):
        for c, (_, ds_label) in enumerate(datasets):
            ax = axes[r, c]
            if r == 0:
                ax.set_title(ds_label, loc="left")
            if c == 0:
                ax.set_ylabel(model_label)
            ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    return fig, axes


def draw(ax, g, strat, y, sd=None):
    label, color, marker, ls = STYLE[strat]
    lw = 1.8 if strat == "dual_tail" else 1.1
    ax.plot(g.p, y, color=color, marker=marker, ms=3.5, lw=lw, ls=ls, label=label, zorder=4 if lw > 1.5 else 3)
    if sd is not None:
        ax.fill_between(g.p, y - sd, y + sd, color=color, alpha=0.15, lw=0, zorder=2)


def finish(fig, axes, extra_handles, extra_labels, ylabel, path):
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles + extra_handles, labels + extra_labels, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.5)
    fig.supxlabel("fraction of corpus re-embedded (p)", fontsize=9)
    fig.supylabel(ylabel, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path)
    print(f"Saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="procrustes", choices=["procrustes", "lowrank", "mlp"])
    p.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS))
    args = p.parse_args()

    s = pd.read_csv(results_dir(args.old_model) / "e1_summary.csv")
    old_label = MODELS[args.old_model]["label"]
    pairs = [(m, f"{old_label} → {MODELS[m]['label']}") for m in MIGRATIONS[args.old_model] if m in set(s.new_model)]
    datasets = [d for d in DATASETS if d[0] in set(s.dataset)]
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight",
    })
    out = figures_dir(args.old_model)
    out.mkdir(parents=True, exist_ok=True)

    # quality relative to full rebuild
    fig, axes = grid(datasets, pairs)
    for r, (model, _) in enumerate(pairs):
        for c, (ds, _) in enumerate(datasets):
            ax = axes[r, c]
            ax.axhline(1.0, color="black", lw=0.8, zorder=1)
            ax.axhline(0.95, color="#B0B0B0", lw=0.6, ls=(0, (2, 2)), zorder=1)
            full = rows(s, ds, model, "full_rebuild", None)["ndcg@10_mean"].mean()
            for strat in QUALITY:
                g = rows(s, ds, model, strat, args.adapter)
                if len(g):
                    draw(ax, g, strat, g["ndcg@10_mean"] / full, g["ndcg@10_std"].fillna(0) / full)
            ax.margins(x=0.03, y=0.05)
    finish(fig, axes,
           [plt.Line2D([], [], color="black", lw=0.8), plt.Line2D([], [], color="#B0B0B0", lw=0.6, ls=(0, (2, 2)))],
           ["full rebuild (= 1)", "95% of full rebuild"],
           f"nDCG@10 relative to full rebuild (higher = better), adapter: {args.adapter}",
           out / f"e1_quality_vs_p_{args.adapter}.png")

    # bias: share of top 10 from migrated docs
    fig, axes = grid(datasets, pairs)
    for r, (model, _) in enumerate(pairs):
        for c, (ds, _) in enumerate(datasets):
            ax = axes[r, c]
            ax.plot([0, 1], [0, 1], color="black", lw=0.8, zorder=1)
            for strat in BIAS:
                g = rows(s, ds, model, strat, args.adapter)
                g = g[(g.p > 0) & (g.p < 1)]
                if len(g):
                    draw(ax, g, strat, g["top10_from_m_mean"])
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.04, 1.04)
    finish(fig, axes, [plt.Line2D([], [], color="black", lw=0.8)], ["no bias (share = p)"],
           f"share of top 10 that are migrated docs, adapter: {args.adapter}",
           out / f"e1_bias_vs_p_{args.adapter}.png")


if __name__ == "__main__":
    main()
