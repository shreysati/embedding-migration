# Embedding Migration

Serving vector search queries while a corpus is only partly re-embedded with a new model.

When a vector database switches embedding models, every document has to be re-embedded
and the index rebuilt. Until that finishes, the collection holds a mix of old-model and
new-model vectors. This project measures how well different serving strategies work at
each stage of such a migration, whether mixing translated and native vectors hurts HNSW
search, and whether the order of re-embedding matters.

Course project for CSC2508.

## Research questions

- **RQ1 (serving).** At each migrated fraction *p*, which strategy gives the best retrieval
  quality for its cost: the stale index, a query adapter (Drift-Adapter), two indexes
  with rank fusion, or one mixed-version index with translated vectors?
- **RQ2 (index).** In an HNSW index mixing native and translated vectors, are translated
  documents harder for approximate search to find than exact search suggests?
- **RQ3 (order).** Does a coverage-first re-embedding order reach near-rebuild quality at
  a smaller *p* than random order?

## Status

| Stage | Contents | Status |
| --- | --- | --- |
| Baselines | Data loading, embedding cache, exact/HNSW search, evaluation | Done: all 9 within 0.1 nDCG@10 of MTEB |
| E0 | Reproduce Drift-Adapter on AG News | Done: latency reproduced, accuracy not (see below) |
| E1 | Serving strategies across *p* | Done for both migrations, with significance tests |
| E2 | E1 strategies on HNSW indexes | Done for both migrations; native vs translated split to rerun |
| E3 | Re-embedding order | Code ready |

## Requirements

- Python 3.12 (installed automatically by uv)
- [uv](https://docs.astral.sh/uv/)
- Optional: an NVIDIA GPU. On Windows and Linux, PyTorch is installed from the CUDA 12.6
  wheel index (set in `pyproject.toml`). Everything also runs on the CPU.

## Setup

```bash
git clone https://github.com/<user>/embedding-migration.git
cd embedding-migration
uv sync
uv run pytest
```

`uv sync` creates `.venv` and installs the exact versions in `uv.lock`. The tests use a
small synthetic dataset and a fake encoder, so they download nothing.

To check whether PyTorch can see a GPU:

```bash
uv run python scripts/00_check_gpu.py
```

## Usage

The scripts run in order. Each one can be re-run safely: finished work is skipped.

```bash
uv run python scripts/01_download_data.py      # BEIR datasets into data/
uv run python scripts/02_embed.py              # embeddings into cache/
uv run python scripts/03_check_baselines.py    # results/baselines.csv, results/hnsw_check.csv
uv run python scripts/04_reproduce_drift_adapter.py   # E0, results/e0_runs.csv, results/e0_summary.csv
uv run python scripts/05_run_e1.py             # E1, results/e1_runs.csv, e1_summary.csv, e1_pstar.csv
uv run python scripts/06_plot_e1.py            # figures/e1_quality_vs_p_*.png, e1_bias_vs_p_*.png
uv run python scripts/07_significance.py       # results/e1_significance.csv
uv run python scripts/08_run_e2.py             # E2, results/e2_runs.csv
```

### `02_embed.py` options

| Option | Default | Meaning |
| --- | --- | --- |
| `--datasets` | all | Any of `scifact nfcorpus fiqa` |
| `--models` | all | Any of `minilm mpnet bge` |
| `--batch-size` | 64 | Texts per batch |
| `--attn` | `sdpa` | `eager` uses plain attention instead of PyTorch's fused kernels |
| `--device` | `auto` | `cuda`, `cpu`, or `auto` (GPU if available) |

Embedding is saved in chunks of 5,000 texts, so an interrupted run resumes from the last
finished chunk. Every chunk and every saved file is checked for NaN values and unit
length before use.

## E0: Drift-Adapter reproduction

`04_reproduce_drift_adapter.py` follows the setup in Vejendla (2025), MiniLM to MPNet on AG News:

- Database: AG News train articles. Queries: AG News test articles, never used for training.
- Ground truth: exact top-10 neighbours with MPNet for both queries and database.
- Index: FAISS HNSW on the MiniLM vectors, M = 32, efConstruction = 200, efSearch = 50.
- Adapters map MPNet queries into MiniLM space: orthogonal Procrustes (closed form), low-rank
  affine (rank 64) and a residual MLP (256 hidden, GELU, dropout 0.1). The last two learn a
  per-dimension output scale and train with AdamW (lr 3e-4, weight decay 0.01, batch 256, up
  to 50 epochs, early stopping after 5) on MSE, using 20,000 database pairs split 80/20.
- ARR = adapter recall@10 / recall@10 of MPNet searching its own HNSW index. 5 seeds.

Where this differs from the paper, and why:

| Paper | Here | Reason |
| --- | --- | --- |
| 1M database items from the AG News training set | All 120,000 training articles | The training set only has 120,000 |
| 10,000 test queries | All 7,600 test articles | The test set only has 7,600 |
| Residual MLP with skip `x` | Skip is a learned linear layer | MiniLM is 384-d and MPNet 768-d, so `x` can't be added directly. The paper doesn't say how it handled this |
| "Misaligned" baseline | `stale_old_model`: MiniLM queries on the MiniLM index | The paper's baseline isn't defined clearly enough to copy |
| MRR, method not given | 1/rank of the true nearest neighbour within the top 10 | Our reading |

Latency is reported two ways: one query at a time from Python (includes call overhead) and the
per-query time when all queries are mapped in one batch.

A sample run for checking things work: `--n-db 20000 --n-queries 2000`.

### E0 result

Full run: 120,000 database articles, 7,600 queries, 5 seeds.

| Method | ARR | Paper's ARR | Batched latency per query |
| --- | --- | --- | --- |
| MiniLM queries on MiniLM index (no adapter) | 0.546 | – | – |
| Procrustes | 0.500 | 0.974 | 3.1 µs |
| Low-rank affine | 0.308 | 0.983 | 2.6 µs |
| Residual MLP | 0.482 | 0.992 | 7.1 µs |

The speed matches the paper; the accuracy does not. Every adapter lands at or below plain
MiniLM search. That is expected once you notice what an adapter can and can't do: it moves
the query, but the documents are still MiniLM vectors, so the best it can hope for is to
return MiniLM's own neighbours. On AG News, MiniLM and MPNet only share about half of each
query's top 10, so that is the ceiling. Scoring against MiniLM's own neighbours instead
(`recall@10_old_truth`) does not rescue the adapters either, which rules out a mistake in
the ground truth. This ceiling is what E1 tests on real retrieval tasks.

## E1: serving queries mid-migration

`05_run_e1.py` simulates a migration from MiniLM (*A*) to MPNet or bge-small (*B*) on the
three BEIR datasets. A random order decides which documents get re-embedded first; at
stage *p* the first ⌈*pN*⌉ documents in that order are migrated (set *M*) and the rest are
not (*U*). The sets are nested, so later stages contain earlier ones. Every strategy is
scored with nDCG@10 and Recall@100 against the BEIR relevance labels, at
*p* = 0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8 and 1, with 3 seeds (3 different orders).

| Strategy | What gets searched | Query encodings |
| --- | --- | --- |
| `stale` | All documents as *A* vectors, *A* query. Ignores the migration | 1 |
| `dual_rrf` | *A* index over *U* and *B* index over *M*, merged with reciprocal rank fusion (k = 60) | 2 |
| `dual_rrf_all_a` | Same, but the *A* index still holds every document (old index left untouched) | 2 |
| `query_adapter` | All documents as *A* vectors; *B* query mapped into *A* space by an adapter trained on *M* | 1 |
| `mixed` | One *B*-space index: real *B* vectors for *M*, *A* vectors mapped into *B* space for *U* | 1 |
| `mixed_centered` | `mixed`, with the mapped vectors shifted so their mean matches the real *B* vectors in *M* | 1 |
| `mixed_calibrated` | `mixed`, with the mapped vectors shifted and rescaled so their scores have the same mean and spread as real *B* scores | 1 |
| `dual_sized` | The two `dual_rrf` lists, merged by estimated overall rank (rank ÷ share of corpus the list covers) | 2 |
| `dual_calibrated` | The two `dual_rrf` lists, merged by score after moving each query's *A* scores onto its *B* scale by matching mean and spread | 2 |
| `dual_tail` | Same, but the *A*-to-*B* map is fitted on the top 100 of each model's ranking of *M* | 2 |
| `full_rebuild` | Everything re-embedded with *B*. The target, the same at every *p* | 1 |

Adapters (Procrustes, low-rank affine, residual MLP, same settings as E0) are trained only
on documents in *M*, since those are the only pairs that exist mid-migration. They need at
least two migrated documents, so they start at *p* = 0.05. Search is exact here so that
index error doesn't mix in; E2 looks at HNSW.

Why `mixed_centered`: some models, bge-small in particular, place all their vectors near
one shared direction, so a *B* query scores fairly high against any real *B* document.
Mapped *A* vectors don't have that offset. In a plain mixed index the real *B* documents
then beat the mapped ones almost regardless of relevance, and the top 10 fills with
migrated documents. On SciFact with bge-small, plain `mixed` scored close to
*p* × full rebuild at every stage, which is what you'd see if only migrated documents could
ever be retrieved. Shifting the mapped vectors by (mean of real *B* − mean of mapped *B*),
both measured on *M*, removes the offset. It needs nothing beyond the pairs the adapter
is already trained on.

Centring alone only half works: re-normalizing afterwards undoes part of the shift, and
the spread of scores still differs. `mixed_calibrated` skips the re-normalizing (an
inner-product index doesn't need unit vectors) and maps each translated vector *t* to
μ_B + α(*t* − μ_T), where α makes translated scores as spread out as real ones. α is
measured on *M* with other migrated documents as stand-in queries, so no queries or labels
are used. A least-squares slope would be the obvious choice for α, but it shrinks
translated scores toward the mean, which means a translated document can never reach the
top.

RRF has the same kind of problem. It gives rank 1 of a list over 5% of the corpus the same
weight as rank 1 of a list over 95%, so the small list takes far too many slots.
`dual_sized` corrects for list size using ranks alone, but it throws away how strong each
match is (the best migrated document always lands near rank 1/*p*). `dual_calibrated`
uses scores instead. For each query it scores a sample of up to 1,000 migrated documents
with both models, since those have both vectors, and turns every *A* score *x* into
μ_B + σ_B(*x* − μ_A)/σ_A using that query's means and spreads. This is the z-score
normalization used in metasearch. The two lists are then merged by score.

Matching mean and spread assumes the top of the two score distributions has the same
shape. On FiQA with bge-small it doesn't, and `dual_calibrated` let almost no migrated
documents into the top 10. `dual_tail` fits the map where the ranking happens. For each
query it searches *M* with both models (the old index still holds *M*'s *A* vectors), pairs
the *r*-th best *A* score with the *r*-th best *B* score for *r* = 1…100, and fits a line
through those pairs. That line maps *U*'s *A* scores onto the *B* scale. It needs no labels,
and costs one extra search of *M* per query.

`dual_rrf_all_a` has a similar problem for a different reason: a migrated document appears
in both lists, RRF adds its two scores, and so migrated documents get pushed up.

Also recorded:

- **Neighbour agreement**: the share of each query's top 10 that *A* and *B* have in
  common, averaged over queries. `agreement_full` uses every document; `agreement_est`
  uses only the migrated ones, which is what someone could actually measure mid-migration.
- **Top 10 from M** (`top10_from_m`): the share of each query's top 10 that are migrated
  documents. Full rebuild gives the unbiased value (about *p*); a strategy well above it
  is favouring migrated documents.
- **p\***: the smallest *p* from which a strategy stays at or above 95% of full-rebuild
  nDCG@10 for the rest of the migration. If the old model alone is already within 95%,
  stale gets p\* = 0, which means the migration barely changes quality on that dataset.
- Cost: ms per query, index size in MB, and query encodings per query.

`06_plot_e1.py` draws two figures, one panel per dataset and new model (pick the adapter
with `--adapter`):

- `figures/e1_quality_vs_p_<adapter>.png`: nDCG@10 relative to full rebuild, with a band
  of ±1 std over seeds.
- `figures/e1_bias_vs_p_<adapter>.png`: share of the top 10 that are migrated documents.
  The diagonal is the unbiased value.

A quick check on one dataset: `uv run python scripts/05_run_e1.py --datasets scifact --seeds 1`.

`07_significance.py` compares `dual_tail` with the other strategies query by query, using
the per-query scores that `05_run_e1.py` saves in `results/e1_per_query.csv.gz`. Each
query's nDCG@10 is averaged over the three migration orders first. Then, for every
dataset, model and stage, it reports the mean difference, a 95% bootstrap interval and a
paired randomization test (Smucker et al., 2007), Holm-corrected across the whole table.
Against stale it also checks non-inferiority: the interval's lower end must be above
−0.005 nDCG@10, a margin fixed before running the test.

### E1 result (Procrustes adapters, 3 seeds)

p\*: the smallest migrated fraction from which a strategy stays at 95%+ of full-rebuild
nDCG@10. "–" means it never gets there before the rebuild is finished.

| Strategy | SciFact → MPNet | SciFact → bge | NFCorpus → MPNet | NFCorpus → bge | FiQA → MPNet | FiQA → bge |
| --- | --- | --- | --- | --- | --- | --- |
| stale | 0 | – | – | – | – | – |
| `dual_rrf` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| `query_adapter` | – | – | – | – | – | – |
| `mixed_calibrated` | 1.0 | 1.0 | 0.8 | 1.0 | 1.0 | 1.0 |
| `dual_calibrated` | 0 | 0.8 | 0.2 | 0.8 | 1.0 | 1.0 |
| `dual_tail` | 0 | 0.6 | 0.1 | 0.4 | 1.0 | 0.6 |

(For SciFact → MPNet, stale is already within 95% of the rebuild, so p\* = 0 there says
little.) In every run, `dual_tail` stayed within 0.004 nDCG@10 of stale or above it, and
its share of migrated documents in the top 10 tracked *p* within 0.03. Plain RRF fell up to
0.15 below stale mid-migration. The query adapter never reached stale on any pair.

**Held-out check.** `mixed_calibrated`, `dual_calibrated` and `dual_tail` were designed
while looking at SciFact and FiQA only. Before running NFCorpus, the expected outcome was
written in NOTES.md and committed: `dual_tail` never more than 0.005 below stale, its
top-10 share within 0.05 of *p*, and plain mixed with bge-small near 1.0. All three held.

## E2: the same strategies on HNSW

E1 uses exact search so that only the strategy matters. `08_run_e2.py` repeats the main
strategies on HNSW indexes (M = 32, efConstruction = 200), set up the way a real system
would be mid-migration:

| Index | What's in it | Over the migration |
| --- | --- | --- |
| Old | *A* vectors of every document | Built once, never changed. Searched with a filter (FAISS `IDSelectorBitmap`) when only *U* or only *M* is wanted |
| New | *B* vectors of migrated documents | Grows: each stage adds only the newly migrated documents |
| Mixed | Real *B* for *M*, calibrated mapped vectors for *U* | Rebuilt at every stage, because the mapping is refitted as *M* grows |
| Full rebuild | *B* vectors of every document | The target |

It runs at *p* = 0.05, 0.2, 0.4, 0.6, 0.8 and efSearch = 100, 200, 400 (each list returns
k = 100), with one migration order by default. Each strategy is compared with its own
exact-search version, which separates index error from strategy error. Recorded per
stage: nDCG@10, the share of the top 10 that matches exact search, the share of possible
results HNSW failed to return, query time, and index build or add time.

The thing to watch is filtered search. When a filter lets few documents through (*M* early
in the migration, *U* late), the HNSW walk can end before finding k of them. This is the
problem filtered-search methods such as ACORN were designed for. `dual_tail` relies on
both filtered lists: the *U* list for results, the *M* list for its calibration line.

The first SciFact run showed it: at *p* = 0.05 and efSearch = 100, filtered search over
the 260 migrated documents lost 12% of results, and `dual_tail` fell 0.012 below stale.
`dual_tail_hybrid` makes the standard fix that vector databases use: when a filter keeps
under 10% of documents, it skips the graph and scans those documents exactly, which is
cheap precisely because there are few of them. The 10% cutoff was fixed before running E2
on NFCorpus and FiQA.

For RQ2, E2 also splits the mixed index's HNSW recall by document type: of exact
search's top 10, how many native (migrated) and how many translated (unmigrated)
documents HNSW finds (`recall10_migrated_docs`, `recall10_unmigrated_docs`).

## E3: re-embedding order

`10_run_e3.py` reruns E1's stages (exact search, Procrustes adapters, 3 seeds) under three
orders from `src/orders.py`:

| Order | What it re-embeds next |
| --- | --- |
| random | a random document (identical to E1) |
| stratified | k-means (√N clusters, spherical) on the old vectors; every prefix takes each cluster in proportion to its size |
| coverage | the documents least similar to anything already migrated (greedy farthest-first in steps of 0.5% of the corpus, up to 80%) |

Coverage-first needs only the old vectors, no trained uncertainty model (compare FastFill).
Orders are computed once per dataset and old model and cached next to the embeddings.

For every strategy it reports p\* and the area under the nDCG@10-vs-*p* curve (trapezoid
rule over the *p* grid; higher means quality came back sooner). Adapter strategies have no
score at *p* = 0, so their curves start at stale's score, which is what the system serves
then. Orders are compared with random query by query: each query's area is averaged over
seeds, then tested with the paired randomization test and Holm correction. It also records
how well the migrated set covers the corpus: the average best similarity from unmigrated
to migrated documents in the old model's space.

```
uv run python scripts/10_run_e3.py                       # MiniLM migration
uv run python scripts/10_run_e3.py --old-model ada002    # OpenAI migration
```

## Second migration: OpenAI models through OpenRouter

Everything above starts from MiniLM. To check that the results aren't specific to one old
model, the same experiments run on a migration that real teams made: OpenAI's
`text-embedding-ada-002` (old) to `text-embedding-3-small` and `text-embedding-3-large`
(new), with 1536- and 3072-dimensional vectors, called through
[OpenRouter](https://openrouter.ai)'s embeddings API.

```
set OPENROUTER_API_KEY=sk-or-...                      # CMD; only lasts for this window
uv run python scripts/09_embed_api.py                 # dry run: availability, price, cost estimate
uv run python scripts/09_embed_api.py --go            # embed, stops before passing --max-dollars (default 6)
uv run python scripts/05_run_e1.py --old-model ada002 --adapters procrustes
uv run python scripts/06_plot_e1.py --old-model ada002
uv run python scripts/07_significance.py --old-model ada002
uv run python scripts/08_run_e2.py --old-model ada002
```

Results go to `results/from_ada002/` and figures to `figures/from_ada002/`, so the MiniLM
results are left alone. The vectors are cached like the local models' and saved every
5,000 texts, so a stopped run carries on without paying twice. The API models can change
behind the same name, so the cached vectors (and the date they were made, in each
`info.json`) are the record of what was measured. The API key is read from the
environment and never written to disk.

## Data and models

| Dataset (BEIR) | Documents | Test queries |
| --- | --- | --- |
| SciFact | 5,183 | 300 |
| NFCorpus | 3,633 | 323 |
| FiQA-2018 | 57,638 | 648 |

| Key | Model | Dimensions | Role |
| --- | --- | --- | --- |
| `minilm` | sentence-transformers/all-MiniLM-L6-v2 | 384 | old model *A* |
| `mpnet` | sentence-transformers/all-mpnet-base-v2 | 768 | upgrade *B₁* (Drift-Adapter's pair) |
| `bge` | BAAI/bge-small-en-v1.5 | 384 | upgrade *B₂* |

Documents are embedded as `title + " " + text`, following BEIR. Vectors are L2-normalized
and compared by inner product. bge-small gets its retrieval instruction
(`Represent this sentence for searching relevant passages: `) in front of queries only.

## Baseline check

`03_check_baselines.py` runs exact search over each full collection and compares nDCG@10
with published results. A gap of up to about 1.5 points is treated as a match.

| nDCG@10 (×100) | SciFact | NFCorpus | FiQA |
| --- | --- | --- | --- |
| MiniLM | 64.5 (64.5) | 31.6 (31.6) | 36.9 (36.9) |
| MPNet | 65.6 (65.6) | 33.3 (33.3) | 50.0 (50.0) |
| bge-small | 71.3 (71.3) | 34.3 (34.3) | 40.3 (40.3) |

Ours first, published in brackets. Published values: MiniLM and MPNet from the MTEB results
repository, bge-small from its model card (`PUBLISHED_NDCG10` in `src/config.py`).

The same script builds an HNSW index (M = 32, efConstruction = 200) over each collection
and reports ANN recall@10 against exact search for efSearch from 16 to 256.

## Project structure

```
embedding-migration/
├── pyproject.toml          dependencies and tool settings
├── uv.lock                 locked versions
├── src/
│   ├── config.py           datasets, models, paths, published scores
│   ├── data.py             BEIR download and loading
│   ├── embed.py            encoding, chunked cache, vector checks
│   ├── search.py           exact and HNSW search (FAISS), ANN recall
│   ├── adapters.py         Procrustes, low-rank affine, residual MLP
│   ├── agnews.py           AG News loader
│   ├── e0.py               E0 comparison (ground truth, ARR, latency)
│   ├── migration.py        E1 migration stages, serving strategies, RRF, agreement
│   ├── stats.py            paired randomization test, bootstrap interval, Holm correction
│   ├── hnsw_migration.py   E2: filtered and growing HNSW indexes, strategies on HNSW
│   ├── openrouter.py       API embedding client: batching, retries, spending cap
│   ├── orders.py           E3: random, stratified and coverage-first re-embedding orders
│   └── metrics.py          nDCG@10 and Recall@100 (pytrec_eval)
├── scripts/
│   ├── 00_check_gpu.py
│   ├── 01_download_data.py
│   ├── 02_embed.py
│   ├── 03_check_baselines.py
│   ├── 04_reproduce_drift_adapter.py
│   ├── 05_run_e1.py
│   ├── 06_plot_e1.py
│   ├── 07_significance.py
│   ├── 08_run_e2.py
│   ├── 09_embed_api.py
│   ├── 10_run_e3.py
│   └── gpu_stress_test.py  isolates GPU failures (matmul, attention, model)
├── tests/
│   ├── test_pipeline.py
│   ├── test_e0.py
│   ├── test_e1.py
│   ├── test_e2.py
│   ├── test_openrouter.py
│   ├── test_orders.py
│   └── test_stats.py
├── results/                CSV outputs
└── figures/                plots
```

`data/`, `cache/` and `.venv/` are not tracked.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `CUDA error: an illegal memory access` or `unspecified launch failure` | Run `scripts/gpu_stress_test.py` to see which part fails. Try `--attn eager`. If crashes continue, use `--device cpu`; the run resumes from saved chunks |
| `CUDA out of memory` | Lower `--batch-size` |
| `00_check_gpu.py` shows a `+cpu` PyTorch build | `uv sync --reinstall-package torch` |
| bge-small scores far below the published values | The query instruction is missing; check `query_prefix` in `src/config.py` and re-embed |
| `Cached ids ... don't match` | The dataset changed after embedding; delete that folder under `cache/` and re-run |

## References

- Thakur et al. BEIR: A heterogeneous benchmark for zero-shot evaluation of information
  retrieval models. NeurIPS Datasets and Benchmarks, 2021.
- Vejendla. Drift-Adapter: A practical approach to near zero-downtime embedding model
  upgrades in vector databases. EMNLP, 2025.
- Malkov and Yashunin. Efficient and robust approximate nearest neighbor search using
  hierarchical navigable small world graphs. IEEE TPAMI, 2020.
- Douze et al. The Faiss library. arXiv:2401.08281, 2024.
- Cormack, Clarke and Buettcher. Reciprocal rank fusion outperforms Condorcet and
  individual rank learning methods. SIGIR, 2009.
- Montague and Aslam. Relevance score normalization for metasearch. CIKM, 2001.
- Smucker, Allan and Carterette. A comparison of statistical significance tests for
  information retrieval evaluation. CIKM, 2007.
