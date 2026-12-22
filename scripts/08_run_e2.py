"""E2: do the E1 results hold when every index is HNSW instead of exact search?

    uv run python scripts/08_run_e2.py --datasets scifact      # quick try
    uv run python scripts/08_run_e2.py                         # everything

For each dataset and new model (one migration order by default), at p = 5, 20, 40, 60
and 80% migrated, and efSearch = 100, 200, 400 (with k = 100 results per list):

    - the old HNSW index is built once over every A vector and searched with a filter
      when only U or only M is wanted
    - the new HNSW index grows: each stage adds just the newly migrated docs
    - the calibrated mixed index is rebuilt at every stage (its mapping changes)

Each strategy is scored with nDCG@10 and compared with its own exact-search version from
E1, so the difference is the index's fault, not the strategy's. Uses the Procrustes
adapter for the mixed index.

dual_tail_hybrid is dual_tail with one change: a list whose filter keeps under 10% of the
docs is scanned exactly instead of searched through the graph (see src/hnsw_migration.py).
It was added after the first SciFact run showed filtered search losing results at p = 0.05.

Writes results/e2_runs.csv.
"""

import argparse
import time

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.config import MIGRATIONS, results_dir
from src.data import load_beir
from src.embed import get_embeddings, is_cached
from src.hnsw_migration import GrowingIndex, build_hnsw, run_stage_hnsw, split_overlap, top10_overlap
from src.metrics import evaluate
from src.migration import dual_tail, migrated_ids, mixed_vectors, rrf_merge, search, to_run

K = 100
P_VALUES = [0.05, 0.2, 0.4, 0.6, 0.8]
EF_VALUES = [100, 200, 400]


def load_vectors(ds, key):
    for kind in ("docs", "queries"):
        if not is_cached(ds.name, key, kind):
            raise SystemExit(f"No cached {kind} for {key} on {ds.name}. Run 02_embed.py first.")
    return get_embeddings(ds, key, "docs")[0], get_embeddings(ds, key, "queries")[0]


def exact_runs(a_docs, a_q, b_docs, b_q, calibrated, doc_ids, query_ids, m, u):
    """The same strategies with exact search, to compare HNSW against."""
    runs = {}
    s, i = search(a_docs, a_q, K)
    runs["stale"] = to_run(s, i, doc_ids, query_ids)
    s, i = search(b_docs, b_q, K)
    runs["full_rebuild"] = to_run(s, i, doc_ids, query_ids)
    s, i = search(calibrated, b_q, K)
    runs["mixed_calibrated"] = to_run(s, i, doc_ids, query_ids)
    runs["dual_tail"] = dual_tail(a_docs, a_q, b_docs, b_q, doc_ids, query_ids, m, u, K)
    _, ia = search(a_docs[u], a_q, K)
    _, ib = search(b_docs[m], b_q, K)
    runs["dual_rrf"] = {qid: rrf_merge([[doc_ids[u[j]] for j in ia[qi]], [doc_ids[m[j]] for j in ib[qi]]], K)
                        for qi, qid in enumerate(query_ids)}
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "fiqa"])
    p.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS))
    p.add_argument("--new-models", nargs="+", default=None, help="default: the old model's usual pair")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--ps", nargs="+", type=float, default=P_VALUES)
    p.add_argument("--efs", nargs="+", type=int, default=EF_VALUES)
    args = p.parse_args()

    old = args.old_model
    new_models = args.new_models or MIGRATIONS[old]
    out = results_dir(old)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.datasets:
        ds = load_beir(name)
        a_docs, a_q = load_vectors(ds, old)
        t0 = time.time()
        a_index = build_hnsw(a_docs)
        a_build = time.time() - t0
        print(f"\n{name}: old HNSW index over {len(a_docs):,} docs built in {a_build:.0f}s")
        for new in new_models:
            b_docs, b_q = load_vectors(ds, new)
            t0 = time.time()
            b_full = build_hnsw(b_docs)
            b_full_build = time.time() - t0
            print(f"{name} {old}->{new}: full rebuild HNSW index built in {b_full_build:.0f}s")
            for seed in range(args.seeds):
                order = np.random.default_rng(seed).permutation(len(ds.doc_ids))
                b_m = GrowingIndex(b_docs.shape[1])
                n_done = 0
                for frac in sorted(args.ps):
                    m = migrated_ids(order, frac)
                    u = np.setdiff1d(np.arange(len(ds.doc_ids)), m)
                    # grow the new index by the docs migrated since the last stage
                    t0 = time.time()
                    b_m.add(b_docs, order[n_done:len(m)])
                    n_done = len(m)
                    add_s = time.time() - t0
                    # the mixed index has to be rebuilt: the mapping for U changed
                    t0 = time.time()
                    calibrated = mixed_vectors(a_docs, b_docs, m, u, "procrustes", seed)[2]
                    mixed_index = build_hnsw(calibrated)
                    mixed_build = time.time() - t0

                    exact = exact_runs(a_docs, a_q, b_docs, b_q, calibrated, ds.doc_ids, ds.query_ids, m, u)
                    exact_ndcg = {s: evaluate(r, ds.qrels)["ndcg@10"] for s, r in exact.items()}
                    m_ids = {ds.doc_ids[j] for j in m}
                    for ef in args.efs:
                        results = run_stage_hnsw(a_index, b_full, b_m, mixed_index, a_q, b_q,
                                                 ds.doc_ids, ds.query_ids, m, u, K, ef, a_docs, b_docs)
                        line = {}
                        for strategy, (run, info) in results.items():
                            score = evaluate(run, ds.qrels)
                            ref_name = "dual_tail" if strategy == "dual_tail_hybrid" else strategy
                            overlap = top10_overlap(run, exact[ref_name])
                            native_rec, other_rec = split_overlap(run, exact[ref_name], m_ids)
                            line[strategy] = (score["ndcg@10"], overlap)
                            rows.append({
                                "dataset": name, "new_model": new, "seed": seed, "p": frac, "ef_search": ef,
                                "strategy": strategy, "ndcg@10": score["ndcg@10"], "recall@100": score["recall@100"],
                                "exact_ndcg@10": exact_ndcg[ref_name], "top10_overlap_with_exact": overlap,
                                "recall10_migrated_docs": native_rec, "recall10_unmigrated_docs": other_rec,
                                "ms_per_query": info["ms_per_query"], "short": info["short"],
                                "old_index_build_s": a_build, "full_index_build_s": b_full_build,
                                "new_index_add_s": add_s, "mixed_index_build_s": mixed_build,
                            })
                        shown = ["stale", "dual_rrf", "dual_tail", "dual_tail_hybrid", "mixed_calibrated",
                                 "full_rebuild"]
                        labels = {"dual_tail_hybrid": "hybrid", "mixed_calibrated": "mixed_cal", "full_rebuild": "full"}
                        text = " ".join(f"{labels.get(s, s)}={line[s][0]:.3f}({line[s][1]:.2f})"
                                        for s in shown if s in line)
                        miss = " ".join(f"{labels.get(s, s)} {results[s][1]['short']:.3f}"
                                        for s in ("dual_tail", "dual_tail_hybrid") if s in results)
                        print(f"  seed {seed} p={frac:<4} ef={ef:<3} {text}  | missing: {miss}")
                    print(f"  seed {seed} p={frac:<4} new index +{len(order[:n_done]):,} docs total, "
                          f"add {add_s:.1f}s; mixed index rebuild {mixed_build:.0f}s")
                pd.DataFrame(rows).to_csv(out / "e2_runs.csv", index=False)

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "e2_runs.csv", index=False)
    print("\nStage lines show nDCG@10 (share of top 10 matching exact search).")

    # how much each strategy loses by going from exact search to HNSW, averaged over datasets/models/p
    runs["loss"] = runs["exact_ndcg@10"] - runs["ndcg@10"]
    pd.set_option("display.width", 160)
    for col, title in (("loss", "nDCG@10 lost vs exact search"),
                       ("top10_overlap_with_exact", "share of top 10 matching exact search"),
                       ("short", "share of possible results HNSW didn't return")):
        print(f"\n{title} (mean over datasets, models and p):")
        print(runs.pivot_table(index="strategy", columns="ef_search", values=col, aggfunc="mean").round(4).to_string())
    # RQ2: in the mixed index, unmigrated docs are translated vectors. Are they harder to find?
    mixed = runs[runs.strategy == "mixed_calibrated"]
    if len(mixed):
        print("\nmixed index: HNSW recall of exact top 10, native (migrated) vs translated (unmigrated) docs")
        split = mixed.pivot_table(index="ef_search", values=["recall10_migrated_docs", "recall10_unmigrated_docs"],
                                  aggfunc="mean").round(4)
        print(split.rename(columns={"recall10_migrated_docs": "native", "recall10_unmigrated_docs": "translated"})
              .to_string())
        by_p = mixed[mixed.ef_search == mixed.ef_search.min()]
        print("by p at the smallest efSearch (native / translated):")
        tab = by_p.groupby("p")[["recall10_migrated_docs", "recall10_unmigrated_docs"]].mean().round(4)
        print(tab.rename(columns={"recall10_migrated_docs": "native", "recall10_unmigrated_docs": "translated"})
              .to_string())

    low_ef = runs[runs.ef_search == runs.ef_search.min()]
    for strat in ("dual_tail", "dual_tail_hybrid"):
        sub = low_ef[low_ef.strategy == strat]
        print(f"\n{strat} at the smallest efSearch, by p: missing results, then nDCG@10 minus stale")
        print(sub.pivot_table(index=["dataset", "new_model"], columns="p", values="short").round(3).to_string())
        stale = low_ef[low_ef.strategy == "stale"].set_index(["dataset", "new_model", "seed", "p"])["ndcg@10"]
        gain = sub.set_index(["dataset", "new_model", "seed", "p"])["ndcg@10"] - stale
        print(gain.groupby(["dataset", "new_model", "p"]).mean().unstack("p").round(3).to_string())
    print(f"\nSaved {out / 'e2_runs.csv'}")


if __name__ == "__main__":
    main()
