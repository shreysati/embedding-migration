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
| Baselines | Data loading, embedding cache, exact/HNSW search, evaluation | In progress |
| E0 | Reproduce Drift-Adapter on AG News | Planned |
| E1 | Serving strategies across *p* | Planned |
| E2 | HNSW effect on translated vectors | Planned |
| E3 | Re-embedding order | Planned |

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
| MiniLM | 64.5 | 31.7 | — |
| MPNet | 65.6 | — | 50.0 |
| bge-small | 71.3 | 34.3 | 40.3 |

Sources: bge-small model card (MTEB); MPNet values as quoted from MTEB in the
fin-mpnet-base model card; MiniLM from arXiv 2609.15576. Missing values are still to be
filled in from the MTEB leaderboard (`PUBLISHED_NDCG10` in `src/config.py`).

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
│   └── metrics.py          nDCG@10 and Recall@100 (pytrec_eval)
├── scripts/
│   ├── 00_check_gpu.py
│   ├── 01_download_data.py
│   ├── 02_embed.py
│   ├── 03_check_baselines.py
│   └── gpu_stress_test.py  isolates GPU failures (matmul, attention, model)
├── tests/
│   └── test_pipeline.py
└── results/                CSV outputs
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
