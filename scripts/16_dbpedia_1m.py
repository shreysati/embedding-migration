"""The serving strategies on 1,000,000 documents: a real ada-002 to text-embedding-3-large migration.

    set OPENROUTER_API_KEY=sk-or-...
    uv run python scripts/16_dbpedia_1m.py --shards 2     # does it run? 1.5 GB of downloads
    uv run python scripts/16_dbpedia_1m.py                # the real thing: 1M docs, 19 GB of downloads

Two public Hugging Face datasets hold OpenAI vectors for the same first 1M docs of BEIR's
DBpedia-Entity, so nobody has to pay for embedding the corpus again:

    KShivendu/dbpedia-entities-openai-1M                              ada-002, 1536 dimensions
    Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M    3-large, cut to 1536 dimensions

Only the 400 test queries need the API, which costs well under a cent. 3-large returns 3072
numbers; keeping the first 1536 and rescaling to length 1 is how OpenAI shortens it.

The vectors never have to fit in memory. Files are downloaded one at a time, scored against
every query, and deleted. What's left is one score per query and doc for each model (3.2 GB in
all), and every strategy can be computed exactly from those. A stopped run picks up at the first
file it hasn't scored.

The two datasets list the docs in different orders, so scores are matched up by doc id at the end
and docs missing from either one are left out. That's also why --shards 2 only leaves a few
thousand docs: it takes 2 of 26 files from each, and few docs are in both.

The relevance labels cover all 4.6M docs of the full collection, so only labels for docs we have are
kept, and queries with no relevant doc left are dropped. That makes these nDCG numbers comparable with
each other, but not with published DBpedia-Entity results.

Writes dbpedia1m_runs.csv and dbpedia1m_tests.csv in results/from_ada002/.
"""

import argparse
import csv
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.calibration import _top_stats
from src.config import CACHE_DIR, MODELS, results_dir
from src.embed import check_vectors
from src.fusion import Lists, expected_line, fused, merge_lists, rrf, tail, unpaired
from src.metrics import evaluate
from src.migration import migrated_ids, share_from_m, to_run
from src.stats import bootstrap_ci, holm, randomization_test

OLD = ("KShivendu/dbpedia-entities-openai-1M", "openai")
NEW = ("Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M", "text-embedding-3-large-1536-embedding")
HF = "https://huggingface.co/datasets"
BEIR = "BeIR/dbpedia-entity"
QRELS = f"{HF}/BeIR/dbpedia-entity-qrels/resolve/main/test.tsv"
DIM = 1536
P_VALUES = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
STRATEGIES = ["dual_rrf", "dual_tail_unpaired", "dual_refz", "dual_tail", "dual_fused"]
K = 100
WORK = CACHE_DIR / "dbpedia1m"


def fetch(url, path):
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    return path


def parquet_names(repo, folder):
    """The parquet files in one folder of a Hugging Face dataset, in order."""
    from huggingface_hub import HfApi
    names = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.startswith(folder) and f.endswith(".parquet"))
    if not names:
        raise SystemExit(f"No parquet files in {repo}/{folder}. The dataset may have been reorganized.")
    return names


def read_shard(repo, name, column):
    """Download one parquet file, return (doc ids, unit vectors), and delete it."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(repo, name, repo_type="dataset", local_dir=WORK / "shards"))
    table = pq.read_table(path, columns=["_id", column])
    ids = table.column("_id").to_pylist()
    vecs = table.column(column).combine_chunks().flatten().to_numpy(zero_copy_only=False)
    vecs = vecs.astype(np.float32).reshape(len(ids), DIM)
    del table
    path.unlink()
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    check_vectors(vecs, name)
    return ids, vecs


def load_queries():
    """Test queries and their labels, straight from BEIR's files."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    WORK.mkdir(parents=True, exist_ok=True)
    texts = {}
    for name in parquet_names(BEIR, "queries/"):
        table = pq.read_table(hf_hub_download(BEIR, name, repo_type="dataset"), columns=["_id", "text"])
        texts.update(zip(map(str, table.column("_id").to_pylist()), table.column("text").to_pylist()))
    qrels = {}
    with open(fetch(QRELS, WORK / "test.tsv"), encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for q, d, score in reader:
            qrels.setdefault(q, {})[d] = int(score)
    ids = sorted(q for q in qrels if q in texts)
    return ids, [texts[q] for q in ids], qrels


def embed_queries(texts):
    """Both models' query vectors, cached. Returns (old, new)."""
    out = []
    for key in ("ada002", "te3large"):
        path = WORK / f"queries_{key}.npy"
        if not path.exists():
            from src.openrouter import OpenRouterModel, list_models
            name = MODELS[key]["name"]
            model = OpenRouterModel(name, list_models()[name], {"max": 0.25, "spent": 0.0})
            np.save(path, model.encode(texts))
            print(f"embedded {len(texts)} queries with {key}: {model.tokens_used} tokens, "
                  f"${model.budget['spent']:.5f}")
        v = np.load(path)[:, :DIM]
        out.append((v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32))
    return out


def score_files(label, repo, column, q, limit):
    """Score every query against every doc of one dataset, a file at a time. Returns [(ids file, scores file)]."""
    names = parquet_names(repo, "data/")[:limit]
    done = []
    for i, name in enumerate(names):
        ids_file, scores_file = WORK / f"{label}_{i:02d}_ids.json", WORK / f"{label}_{i:02d}_scores.npy"
        if not (ids_file.exists() and scores_file.exists()):
            t0 = time.time()
            ids, vecs = read_shard(repo, name, column)
            np.save(scores_file, q @ vecs.T)
            ids_file.write_text(json.dumps(ids))     # written last, so a half-finished file gets redone
            print(f"  {label} model, file {i + 1}/{len(names)}: {len(ids):,} docs in {time.time() - t0:.0f}s",
                  flush=True)
        done.append((ids_file, scores_file))
    return done


def match_up(old_files, new_files, n_queries):
    """Line the two models' scores up by doc id. Returns (doc ids, old scores, new scores)."""
    old_ids = [json.loads(f.read_text()) for f, _ in old_files]
    new_ids = [json.loads(f.read_text()) for f, _ in new_files]
    both = set().union(*new_ids) & set().union(*old_ids)
    column = {}
    for ids in old_ids:
        for d in ids:
            if d in both and d not in column:
                column[d] = len(column)
    out = []
    for ids_per_file, files in ((old_ids, old_files), (new_ids, new_files)):
        scores = np.empty((n_queries, len(column)), dtype=np.float32)
        for ids, (_, path) in zip(ids_per_file, files):
            pos = [(j, column[d]) for j, d in enumerate(ids) if d in column]
            if pos:
                take, put = np.array(pos).T
                scores[:, put] = np.load(path)[:, take]
        out.append(scores)
    print(f"{sum(map(len, old_ids)):,} docs with old vectors, {sum(map(len, new_ids)):,} with new ones, "
          f"{len(column):,} with both")
    return list(column), *out


def top(scores, rows, k=K, block=25):
    """Best k of scores[:, rows] per query, best first, as (scores, rows). In blocks to save memory."""
    if len(rows) == 0:
        return None
    k = min(k, len(rows))
    out_s, out_r = [], []
    for lo in range(0, len(scores), block):
        part = scores[lo:lo + block][:, rows]
        i = np.argpartition(-part, k - 1, axis=1)[:, :k]
        s = np.take_along_axis(part, i, 1)
        o = np.argsort(-s, axis=1, kind="stable")
        out_s.append(np.take_along_axis(s, o, 1))
        out_r.append(rows[np.take_along_axis(i, o, 1)])
    return np.concatenate(out_s), np.concatenate(out_r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shards", type=int, default=26, help="how many of each dataset's 26 files to use")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--ps", nargs="+", type=float, default=P_VALUES)
    args = p.parse_args()

    qids, texts, qrels = load_queries()
    q_old, q_new = embed_queries(texts)
    doc_ids, s_old, s_new = match_up(score_files("old", *OLD, q_old, args.shards),
                                     score_files("new", *NEW, q_new, args.shards), len(qids))
    n = len(doc_ids)
    have = set(doc_ids)
    qrels = {q: {d: v for d, v in qrels[q].items() if d in have} for q in qids}
    keep = [i for i, q in enumerate(qids) if any(v > 0 for v in qrels[q].values())]
    qids, s_old, s_new = [qids[i] for i in keep], s_old[keep], s_new[keep]
    qrels = {q: qrels[q] for q in qids}
    print(f"{n:,} docs, {len(qids)} queries with a relevant doc among them "
          f"({np.mean([sum(v > 0 for v in qrels[q].values()) for q in qids]):.1f} each)")

    everyone = np.arange(n)

    def run_of(res):
        return to_run(*res, doc_ids, qids)

    def old_score(r):
        return np.take_along_axis(s_old, r, 1)

    def new_score(r):
        return np.take_along_axis(s_new, r, 1)

    all_old, all_new = top(s_old, everyone), top(s_new, everyone)
    ends = {"stale": evaluate(run_of(all_old), qrels), "full_rebuild": evaluate(run_of(all_new), qrels),
            "both": evaluate(run_of(fused(Lists(None, all_old, all_new), old_score, new_score)), qrels)}
    print("nDCG@10: " + ", ".join(f"{k} {v['ndcg@10']:.4f}" for k, v in ends.items()))

    rows, per_query = [], {}
    for seed in range(args.seeds):
        order = np.random.default_rng(seed).permutation(n)
        ref = np.sort(np.random.default_rng(seed + 1000).choice(n, min(5000, n), replace=False))
        stats = _top_stats(s_old[:, ref], 50), _top_stats(s_new[:, ref], 50)
        for frac in args.ps:
            t0 = time.time()
            m = migrated_ids(order, frac)
            u = np.setdiff1d(everyone, m)
            lists = Lists(top(s_old, u), top(s_old, m), top(s_new, m))
            found = {"dual_tail": tail(lists), "dual_fused": fused(lists, old_score, new_score), "dual_rrf": rrf(lists),
                     "dual_tail_unpaired": unpaired(lists, len(m) / n)}
            if len(u):
                (mu_a, sd_a), (mu_b, sd_b) = stats
                found["dual_refz"] = merge_lists([((lists.u_old[0] - mu_a) / sd_a, lists.u_old[1]),
                                                  ((lists.m_new[0] - mu_b) / sd_b, lists.m_new[1])], K)
            else:
                found["dual_refz"] = lists.m_new
            m_ids = {doc_ids[j] for j in m}
            line = []
            for s in STRATEGIES:
                run = run_of(found[s])
                score = evaluate(run, qrels)
                rows.append({"n_docs": n, "seed": seed, "p": frac, "strategy": s, "ndcg@10": score["ndcg@10"],
                             "recall@100": score["recall@100"], "top10_from_m": share_from_m(run, m_ids)})
                per_query.setdefault((s, frac), []).append([score["per_query_ndcg"][q] for q in qids])
                line.append(f"{s.replace('dual_', '')} {score['ndcg@10']:.4f}")
            want = expected_line(ends["stale"]["ndcg@10"], ends["full_rebuild"]["ndcg@10"], frac)
            print(f"  seed {seed} p={frac:<4} line {want:.4f} | " + "  ".join(line) + f"  ({time.time() - t0:.0f}s)",
                  flush=True)
    for k, v in ends.items():
        rows.append({"n_docs": n, "seed": 0, "p": {"stale": 0.0}.get(k, 1.0), "strategy": k, "ndcg@10": v["ndcg@10"],
                     "recall@100": v["recall@100"]})
    out = results_dir("ada002")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "dbpedia1m_runs.csv", index=False)

    # query by query, seeds averaged first
    q = {k: np.mean(v, axis=0) for k, v in per_query.items()}
    fixed = {k: np.array([v["per_query_ndcg"][x] for x in qids]) for k, v in ends.items()}
    tests = []
    for frac in args.ps:
        pairs = [("dual_fused", "full rebuild", q["dual_fused", frac], fixed["full_rebuild"])]
        if frac < 1:
            pairs += [("dual_tail", "stale", q["dual_tail", frac], fixed["stale"])]
            pairs += [("dual_tail", s, q["dual_tail", frac], q[s, frac]) for s in STRATEGIES if s != "dual_tail"]
        for a, b, x, y in pairs:
            lo, hi = bootstrap_ci(x, y)
            tests.append({"p": frac, "x": a, "y": b, "mean_diff": (x - y).mean(), "ci_low": lo, "ci_high": hi,
                          "p_value": randomization_test(x, y)})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p_value)
    tests["significant"] = tests.p_holm < 0.05
    tests.to_csv(out / "dbpedia1m_tests.csv", index=False)
    cell = tests.assign(cell=[f"{d:+.4f}{'*' if s else ' '}" for d, s in zip(tests.mean_diff, tests.significant)],
                        pair=tests.x + " minus " + tests.y)
    print("\nper-query nDCG@10 differences (* = Holm p < 0.05)")
    print(cell.pivot(index="pair", columns="p", values="cell").to_string(na_rep=""))
    print(f"\nSaved dbpedia1m_runs.csv and dbpedia1m_tests.csv in {out}")


if __name__ == "__main__":
    main()
