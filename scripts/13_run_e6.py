"""E6: does a migration need twice the memory?

    uv run python scripts/13_run_e6.py                          # FiQA, MiniLM migration
    uv run python scripts/13_run_e6.py --old-model ada002      # FiQA, OpenAI migration
    uv run python scripts/13_run_e6.py --datasets quora --new-models bge --max-queries 2000 --tag quora

As soon as a doc is migrated, its old vector gets swapped for a small code: scalar quantization, or
product quantization at 16x, 32x and 64x (src/compress.py says why that should be possible). This
measures what the codes cost during the migration, and what they're worth after it. Exact search.

    one line     dual_tail as it is: the line is fitted on migrated docs' codes and then applied to
                 unmigrated docs' full vectors. Codes score lower than full vectors, so it's off
    two lines    first full precision to code, fitted on unmigrated docs (they have both), then code
                 to new model, fitted on migrated docs
    rerank       after the migration, search the new index alone and add 30% of the old model's
                 opinion of its top 100, from the codes. The scale between the two models is the
                 average slope of dual_tail's lines at the last stage before the end

During the migration every row is compared with keeping all old vectors at full precision, query by
query. "no worse" means the 95% interval stays above -0.005 nDCG@10, the same margin as in E1.
rerank is compared with the full rebuild, with a paired randomization test, Holm-corrected.

Writes e6_runs.csv (with --tag quora: e6_quora_runs.csv) in the old model's results folder.
"""

import argparse
import time

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.compress import codecs_for, compress
from src.config import MIGRATIONS, results_dir
from src.data import load_beir
from src.embed import get_embeddings, is_cached
from src.fusion import Lists, fit_line, fused, pair_scores, recode_unmigrated, rerank, tail
from src.metrics import evaluate
from src.migration import migrated_ids, search, to_run
from src.orders import get_order
from src.stats import bootstrap_ci, holm, randomization_test

P_VALUES = [0.1, 0.4, 0.8]
MARGIN = 0.005
K = 100


def load_vectors(ds, key, kind):
    if not is_cached(ds.name, key, kind):
        raise SystemExit(f"No cached {kind} for {key} on {ds.name}.")
    return get_embeddings(ds, key, kind)[0]


def search_rows(vecs, q, rows):
    s, i = search(vecs[rows], q, K)
    return s, rows[i]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS))
    p.add_argument("--new-models", nargs="+", default=None)
    p.add_argument("--datasets", nargs="+", default=["fiqa"])
    p.add_argument("--ps", nargs="+", type=float, default=P_VALUES)
    p.add_argument("--max-queries", type=int, default=0)
    p.add_argument("--tag", default="")
    args = p.parse_args()

    old = args.old_model
    out = results_dir(old)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"e6_{args.tag + '_' if args.tag else ''}runs.csv"
    rows = []
    for name in args.datasets:
        ds = load_beir(name)
        a_docs, a_q = load_vectors(ds, old, "docs"), load_vectors(ds, old, "queries")
        keep = np.arange(len(ds.query_ids))
        if args.max_queries and args.max_queries < len(keep):
            keep = np.sort(np.random.default_rng(0).choice(len(keep), args.max_queries, replace=False))
        a_q, qids = a_q[keep], [ds.query_ids[i] for i in keep]
        qrels = {q: ds.qrels[q] for q in qids}
        n = len(ds.doc_ids)
        order = get_order("random", name, old, a_docs, 0)

        def per_query(res):
            score = evaluate(to_run(*res, ds.doc_ids, qids), qrels)["per_query_ndcg"]
            return np.array([score[q] for q in qids])

        stages = []
        for frac in sorted(args.ps):
            m = migrated_ids(order, frac)
            u = np.setdiff1d(np.arange(n), m)
            stages.append((frac, m, u, search_rows(a_docs, a_q, u)))     # U's full-precision list, same for every codec
        full_bytes = 4 * a_docs.shape[1]
        new = {}
        for key in args.new_models or MIGRATIONS[old]:
            b_docs, b_q = load_vectors(ds, key, "docs"), load_vectors(ds, key, "queries")[keep]
            whole = search(b_docs, b_q, K)
            new[key] = {"docs": b_docs, "q": b_q, "whole": whole, "rebuild": per_query(whole),
                        "lists": [search_rows(b_docs, b_q, m) for _, m, _, _ in stages], "exact": {}}

        for spec in codecs_for(a_docs.shape[1]):
            t0 = time.time()
            codes, size = compress(a_docs, spec)
            coded = [(search_rows(codes, a_q, u), search_rows(codes, a_q, m)) for _, m, u, _ in stages]
            for key, b in new.items():
                def old_score(r, a=codes):
                    return pair_scores(a, a_q, r)

                def new_score(r, d=b["docs"], q=b["q"]):
                    return pair_scores(d, q, r)

                def add(strategy, lines, frac, res, against, b=b, key=key):
                    x = per_query(res)
                    lo, hi = bootstrap_ci(x, against) if (x != against).any() else (0.0, 0.0)
                    kept = full_bytes if spec == "float32" else (1 - frac) * full_bytes + size
                    rows.append({"dataset": name, "new_model": key, "codec": spec, "code_bytes": size,
                                 "strategy": strategy, "lines": lines, "p": frac, "ndcg@10": x.mean(),
                                 "diff": (x - against).mean(), "ci_low": lo, "ci_high": hi, "no_worse": lo > -MARGIN,
                                 "p_value": randomization_test(x, against) if strategy == "rerank" else np.nan,
                                 "full_rebuild": b["rebuild"].mean(),
                                 "old_bytes_per_doc": kept, "new_bytes_per_doc": frac * 4 * b["docs"].shape[1]})

                for (frac, _, _, u_full), (u_code, m_code), m_new in zip(stages, coded, b["lists"]):
                    plain = Lists(u_full, m_code, m_new)
                    twice = recode_unmigrated(plain, u_code)
                    for strategy, merge in (("dual_tail", tail),
                                            ("dual_fused", lambda x: fused(x, old_score, new_score))):
                        if spec == "float32":      # the reference. Nothing is compressed, so one line is right
                            ref = b["exact"][strategy, frac] = per_query(merge(plain))
                            add(strategy, 2, frac, merge(plain), ref)
                            continue
                        ref = b["exact"][strategy, frac]
                        add(strategy, 2, frac, merge(twice), ref)
                        add(strategy, 1, frac, merge(plain), ref)
                slope = float(fit_line(coded[-1][1][0], b["lists"][-1][0])[0].mean())
                add("rerank", 0, 1.0, rerank(b["whole"], old_score, slope), b["rebuild"])
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{name} {old} {spec:8} {size:6.0f} bytes per doc ({full_bytes / size:4.1f}x smaller), "
                  f"{time.time() - t0:.0f}s", flush=True)

    runs = pd.DataFrame(rows)
    after = runs.strategy == "rerank"
    runs.loc[after, "p_holm"] = holm(runs.loc[after, "p_value"])
    runs.to_csv(path, index=False)
    pd.set_option("display.width", 200)
    runs["row"] = [f"{c} ({b:.0f} B)" for c, b in zip(runs.codec, runs.code_bytes)]
    runs["cell"] = [f"{v:.3f}{' ' if ok else '!'}" for v, ok in zip(runs["ndcg@10"], runs.no_worse)]
    for (d, key), g in runs.groupby(["dataset", "new_model"], sort=False):
        print(f"\n{d} {old}->{key}: nDCG@10 with migrated docs' old vectors as codes (full rebuild "
              f"{g.full_rebuild.iloc[0]:.3f})\n! = can't rule out losing more than 0.005 to full-precision old vectors")
        for lines, title in ((2, "two lines"), (1, "one line")):
            t = g[g.lines == lines].pivot(index="row", columns=["strategy", "p"], values="cell")
            print(f"\n{title}\n{t.loc[[r for r in dict.fromkeys(g.row) if r in t.index]].to_string()}")
        r = g[g.strategy == "rerank"].set_index("row")
        print("\nafter the migration: new index only, top 100 re-ranked with the codes")
        print(pd.DataFrame({"nDCG@10": r["ndcg@10"].round(3), "minus full rebuild":
                            [f"{a:+.4f}{'*' if h < 0.05 else ' '} [{lo:+.4f}, {hi:+.4f}]" for a, h, lo, hi in
                             zip(r["diff"], r.p_holm, r.ci_low, r.ci_high)]}, index=r.index).to_string())
    print(f"\n* = Holm p < 0.05. Saved {path}")


if __name__ == "__main__":
    main()
