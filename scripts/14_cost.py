"""What each strategy costs per query and per doc, measured on HNSW, with its quality next to it.

    uv run python scripts/14_cost.py                                      # FiQA, MiniLM -> bge
    uv run python scripts/14_cost.py --old-model ada002 --new-model te3large
    uv run python scripts/14_cost.py --dataset quora --max-queries 1000   # 523k docs
    uv run python scripts/14_cost.py --encode-only                        # just the query encoders, a minute

E1's and E2's ms_per_query numbers can't be used as latency: E1 builds an index inside the timer,
and part of E2's hybrid timing is an estimate. Here every index is built first, FAISS gets one
thread, and queries go one at a time, like requests reaching a server. The three searches behind
the two-index strategies are timed separately, so for each strategy we can report

    one core     everything after the other
    in parallel  the slowest search, plus the merge (what a user would wait if the searches run side by side)

Everything is timed in five passes over the queries and each query keeps its fastest, because other
programs can only make a pass slower. Still, leave the computer alone while this runs.

Merging, line fitting and the extra dot products of dual_fused are timed too. That part is numpy
called one query at a time, so it's an upper limit; a real system would do it in C++. "rerank" is
what's left after the migration in E6: one search of the new index, then the old model's codes for
the 100 docs it returned. The codes are 16x smaller than the vectors, the smallest that cost nothing
in E6.

A search whose filter keeps under 10% of the docs is done as an exact scan, as in E2's hybrid.
Encoding the query usually costs more than all of this, so it's measured as well (local models only,
on the CPU, one query at a time).

Writes cost_<dataset>_<old>_<new>.csv (latency and nDCG@10), memory_<dataset>_<old>_<new>.csv and
encode_ms.csv.
"""

import argparse
import time

import faiss
import numpy as np
import pandas as pd

import _path  # noqa: F401
from src.compress import compress, train_codec
from src.config import LOCAL_MODELS, MIGRATIONS, MODELS, results_dir
from src.data import load_beir
from src.embed import get_embeddings, is_cached
from src.fusion import MISSING, Lists, fit_line, fused, pair_scores, rerank, rrf, tail
from src.hnsw_migration import FLAT_BELOW, GrowingIndex, build_hnsw
from src.metrics import evaluate
from src.migration import migrated_ids, search, to_run
from src.orders import get_order

P_VALUES = [0.05, 0.2, 0.5, 0.8, 0.95]
K = 100
PASSES = 5


def load_vectors(ds, key, kind):
    if not is_cached(ds.name, key, kind):
        raise SystemExit(f"No cached {kind} for {key} on {ds.name}.")
    return get_embeddings(ds, key, kind)[0]


def timed(work, n):
    """Run work(i) for i in range(n), PASSES times. Returns (results, each one's fastest time in ms)."""
    best = np.full(n, np.inf)
    for _ in range(PASSES):
        got = []
        for i in range(n):
            t0 = time.perf_counter()
            got.append(work(i))
            best[i] = min(best[i], 1000 * (time.perf_counter() - t0))
    return got, best


def one_at_a_time(search, q):
    """Run search(query) for every query on its own. Returns (scores, rows, ms per query)."""
    got, ms = timed(lambda i: search(q[i:i + 1]), len(q))
    return np.concatenate([s for s, _ in got]), np.concatenate([r for _, r in got]), ms


def filtered(index, rows, n, vecs, ef):
    """Search `index` for docs in `rows` only: through the graph, or by exact scan if they're few."""
    if len(rows) < FLAT_BELOW * n:
        flat = faiss.IndexFlatIP(vecs.shape[1])
        flat.add(np.ascontiguousarray(vecs[rows], dtype=np.float32))

        def scan(q):
            s, i = flat.search(q, min(K, len(rows)))
            return s, rows[i]
        return scan, "scan"
    mask = np.zeros(n, dtype=bool)
    mask[rows] = True
    bitmap = np.packbits(mask, bitorder="little")
    params = faiss.SearchParametersHNSW(sel=faiss.IDSelectorBitmap(n, faiss.swig_ptr(bitmap)), efSearch=ef)

    def graph(q, keep_alive=bitmap):   # FAISS reads the bitmap, so it has to outlive this call
        return index.search(q, K, params=params)
    return graph, "graph"


def bytes_per_doc(index, n):
    return faiss.serialize_index(index).size / n


def encode_ms(key, texts):
    """Ms to encode each query on its own on the CPU."""
    from src.embed import load_model
    model = load_model(key, device="cpu")
    texts = [MODELS[key]["query_prefix"] + t for t in texts]
    for t in texts[:10]:
        model.encode([t], show_progress_bar=False)
    ms = []
    for t in texts:
        t0 = time.perf_counter()
        model.encode([t], show_progress_bar=False)
        ms.append(1000 * (time.perf_counter() - t0))
    return np.array(ms)


def time_encoders(keys, texts, path):
    """Time the local models among `keys` and put them in the CSV, keeping other models' rows."""
    rows = []
    for key in keys:
        if MODELS[key].get("api"):
            print(f"encoding one query with {key}: API model, not timed")
            continue
        ms = encode_ms(key, texts)
        rows.append({"model": key, "queries": len(texts), "ms": np.median(ms), "ms_p95": np.percentile(ms, 95)})
        print(f"encoding one query with {key}: {np.median(ms):.1f} ms on the CPU, "
              f"95th percentile {np.percentile(ms, 95):.1f}", flush=True)
    if rows:
        new = pd.DataFrame(rows)
        if path.exists():
            before = pd.read_csv(path)
            new = pd.concat([before[~before.model.isin(new.model)], new])
        path.parent.mkdir(parents=True, exist_ok=True)
        new.to_csv(path, index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="fiqa")
    p.add_argument("--old-model", default="minilm", choices=list(MIGRATIONS))
    p.add_argument("--new-model", default=None, help="default: bge for minilm, te3large for ada002")
    p.add_argument("--ps", nargs="+", type=float, default=P_VALUES)
    p.add_argument("--ef", type=int, default=100)
    p.add_argument("--max-queries", type=int, default=0)
    p.add_argument("--no-encode", action="store_true", help="skip timing the query encoders")
    p.add_argument("--encode-only", action="store_true", help="time the query encoders and stop")
    args = p.parse_args()
    if args.encode_only:
        time_encoders(LOCAL_MODELS, load_beir(args.dataset).query_texts[:200], results_dir() / "encode_ms.csv")
        return
    old, new = args.old_model, args.new_model or {"minilm": "bge", "ada002": "te3large"}[args.old_model]
    out = results_dir(old)
    out.mkdir(parents=True, exist_ok=True)

    ds = load_beir(args.dataset)
    a_docs, a_q = load_vectors(ds, old, "docs"), load_vectors(ds, old, "queries")
    b_docs, b_q = load_vectors(ds, new, "docs"), load_vectors(ds, new, "queries")
    keep = np.arange(len(ds.query_ids))
    if args.max_queries and args.max_queries < len(keep):
        keep = np.sort(np.random.default_rng(0).choice(len(keep), args.max_queries, replace=False))
    a_q, b_q, qids = a_q[keep], b_q[keep], [ds.query_ids[i] for i in keep]
    qrels = {q: ds.qrels[q] for q in qids}
    n = len(ds.doc_ids)
    order = get_order("random", ds.name, old, a_docs, 0)
    print(f"{ds.name} {old}->{new}: {n:,} docs, {len(qids)} queries, efSearch {args.ef}, searches on one thread")

    t0 = time.time()
    a_index, b_full = build_hnsw(a_docs), build_hnsw(b_docs)
    print(f"built both full indexes in {time.time() - t0:.0f}s")
    a_index.hnsw.efSearch = b_full.hnsw.efSearch = args.ef
    b_m, done = GrowingIndex(b_docs.shape[1]), 0
    rows = []

    def record(strategy, frac, res, searches, extra):
        """searches: list of per-query ms arrays. extra: per-query ms of everything that isn't a search."""
        ndcg = evaluate(to_run(*res, ds.doc_ids, qids), qrels)["ndcg@10"]
        total, side = sum(searches) + extra, np.max(searches, axis=0) + extra
        rows.append({"strategy": strategy, "p": frac, "ndcg@10": ndcg, "searches": len(searches),
                     "ms_one_core": np.median(total), "ms_one_core_p95": np.percentile(total, 95),
                     "ms_parallel": np.median(side), "ms_parallel_p95": np.percentile(side, 95),
                     "ms_merge": np.median(extra)})

    threads = faiss.omp_get_max_threads()
    for frac in sorted(args.ps):
        m = migrated_ids(order, frac)
        u = np.setdiff1d(np.arange(n), m)
        b_m.add(b_docs, order[done:len(m)])   # adding docs may use every core, searching gets one
        done = len(m)
        b_m.index.hnsw.efSearch = args.ef
        faiss.omp_set_num_threads(1)
        zero = np.zeros(len(qids))
        if frac == min(args.ps):              # these two don't depend on p
            s, r, ms = one_at_a_time(lambda q: a_index.search(q, K), a_q)
            record("stale", 0.0, (s, r), [ms], zero)
            s, r, ms = one_at_a_time(lambda q: b_full.search(q, K), b_q)
            record("full_rebuild", 1.0, (s, r), [ms], zero)

        search_u, how_u = filtered(a_index, u, n, a_docs, args.ef)
        search_m, how_m = filtered(a_index, m, n, a_docs, args.ef)
        if how_m == "scan":
            search_b, _ = filtered(None, m, n, b_docs, args.ef)
        else:
            def search_b(q):
                s, i = b_m.index.search(q, K)
                return s, np.where(i >= 0, b_m.rows[np.maximum(i, 0)], -1)
        su, ru, ms_u = one_at_a_time(search_u, a_q)
        sm, rm, ms_m = one_at_a_time(search_m, a_q)
        sb, rb, ms_b = one_at_a_time(search_b, b_q)
        missing = float(np.mean([(r < 0).mean() for r in (ru, rm, rb)]))
        su, sm, sb = (np.where(r >= 0, s, np.float32(MISSING)) for s, r in ((su, ru), (sm, rm), (sb, rb)))

        def merged(fn):
            """Run a merge one query at a time. Returns ((scores, rows), ms per query)."""
            ones = [Lists((su[i:i + 1], ru[i:i + 1]), (sm[i:i + 1], rm[i:i + 1]), (sb[i:i + 1], rb[i:i + 1]))
                    for i in range(len(qids))]
            got, ms = timed(lambda i: fn(ones[i], i), len(qids))
            return (np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got])), ms

        res, ms = merged(lambda one, i: rrf(one))
        record("dual_rrf", frac, res, [ms_u, ms_b], ms)
        res, ms = merged(lambda one, i: tail(one))
        record("dual_tail", frac, res, [ms_u, ms_m, ms_b], ms)
        res, ms = merged(lambda one, i: fused(one, lambda r: pair_scores(a_docs, a_q[i:i + 1], r),
                                              lambda r: pair_scores(b_docs, b_q[i:i + 1], r)))
        record("dual_fused", frac, res, [ms_u, ms_m, ms_b], ms)
        faiss.omp_set_num_threads(threads)
        print(f"  p={frac:<4} old index for U: {how_u} {np.median(ms_u):.2f} ms, for M: {how_m} "
              f"{np.median(ms_m):.2f} ms, new index: {np.median(ms_b):.2f} ms, missing results {missing:.3f}")

    # after the migration: the new index, plus a code of the old vector per doc
    pq = f"PQ{a_docs.shape[1] // 4}"
    codec = train_codec(a_docs, pq)
    codes = codec.sa_encode(np.ascontiguousarray(a_docs, dtype=np.float32))
    decoded, pq_size = compress(a_docs, pq)
    slope = float(fit_line(search(decoded, a_q, K)[0], search(b_docs, b_q, K)[0])[0].mean())
    faiss.omp_set_num_threads(1)
    s, r, ms = one_at_a_time(lambda q: b_full.search(q, K), b_q)
    got, extra = timed(lambda i: rerank((s[i:i + 1], r[i:i + 1]),
                                        lambda x: (codec.sa_decode(codes[x[0]]) @ a_q[i])[None], slope), len(qids))
    record("rerank", 1.0, (np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got])), [ms], extra)
    faiss.omp_set_num_threads(threads)

    cost = pd.DataFrame(rows)
    stem = f"{ds.name}_{old}_{new}"
    cost.to_csv(out / f"cost_{stem}.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nmedian ms per query (95th percentile), without encoding the query")
    show = cost.assign(one=[f"{a:.2f} ({b:.2f})" for a, b in zip(cost.ms_one_core, cost.ms_one_core_p95)],
                       par=[f"{a:.2f} ({b:.2f})" for a, b in zip(cost.ms_parallel, cost.ms_parallel_p95)])
    show = show[["strategy", "p", "ndcg@10", "one", "par", "ms_merge"]].round(3)
    print(show.rename(columns={"one": "one core", "par": "in parallel", "ms_merge": "of which merge"})
          .to_string(index=False))

    if not args.no_encode:
        time_encoders((old, new), [ds.query_texts[i] for i in keep[:200]], results_dir() / "encode_ms.csv")

    # memory: vectors plus graph links, from the serialized indexes
    a_size, b_size = bytes_per_doc(a_index, n), bytes_per_doc(b_full, n)
    links = a_size - 4 * a_docs.shape[1]
    mem = [("old index only", 0.0, a_size), ("new index only", 1.0, b_size),
           (f"new index, old vectors as {pq} to re-rank with", 1.0, b_size + pq_size)]
    for frac in (0.0, 0.5, 1.0):
        mem += [("both indexes, old vectors kept", frac, a_size + frac * b_size),
                (f"both indexes, migrated ones as {pq}", frac,
                 links + (1 - frac) * 4 * a_docs.shape[1] + pq_size + frac * b_size)]
    mem = pd.DataFrame(mem, columns=["setup", "p", "bytes_per_doc"])
    mem.to_csv(out / f"memory_{stem}.csv", index=False)
    print("\nbytes per doc, vectors and HNSW links")
    print(mem.pivot(index="setup", columns="p", values="bytes_per_doc").round(0).to_string(na_rep=""))
    print(f"\nSaved cost_{stem}.csv and memory_{stem}.csv in {out}")


if __name__ == "__main__":
    main()
