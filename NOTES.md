# Lab notes

## 2026-12-19
- Desktop GTX 1660 Ti crashes while embedding ("illegal memory access" / "unspecified launch failure").
  Happened with PyTorch 2.14.1+cu130 and +cu126, and with both sdpa and eager attention.
- gpu_stress_test: matmul, sdpa_math, sdpa_efficient, model_eager passed; model_sdpa failed.
- Switched pyproject to the cu126 PyTorch index.

## 2026-12-20
- Embedding setup:
  - GPU (cu126, eager attention, batch 64): MiniLM on all three datasets, MPNet on SciFact and NFCorpus.
  - CPU (sdpa, batch 32): MPNet on FiQA (about 2.6 h), bge-small on all three.
- Baselines: all 9 dataset/model pairs within 0.1 nDCG@10 of the MTEB numbers.
- HNSW (M=32, efConstruction=200): recall@10 at efSearch=16 is 0.85 to 0.97, at least 0.99 from efSearch=128.
  bge-small has the lowest recall on every dataset.

## 2026-12-20 (E0 sample: 20k database, 2k queries, 1 seed)
- R@10 ARR: stale 0.520, Procrustes 0.535, low-rank 0.379, MLP 0.514 (paper: 0.974 / 0.983 / 0.992).
- Translation quality (cos to old query): 0.675 / 0.666 / 0.763.
- Recall vs old model's own neighbours: stale 0.994, adapters 0.42-0.57. So scoring against old-model
  ground truth doesn't explain the paper's numbers either.
- Batched latency 2.8-6.5 us per query, close to the paper's 3.1-8.0 us.

## 2026-12-20: prediction for NFCorpus (held out)
Method designed on SciFact and FiQA only. Before running NFCorpus, I expect:
- dual_tail never more than 0.005 below stale at any p, for both new models
- dual_tail top10_from_m within 0.05 of p at every stage
- plain mixed with bge-small: top10_from_m near 1.0 at every stage

## 2026-12-21: E2 prediction (before NFCorpus/FiQA)
dual_tail_hybrid: no missing results at p = 0.05, and nDCG within 0.005 of exact dual_tail at every stage and efSearch.

## 2026-12-21: prediction for ada-002 -> 3-small / 3-large (held out)
- dual_tail never more than 0.005 below stale at any p (E1, exact search)
- dual_tail top10_from_m within 0.05 of p at every stage
- dual_tail_hybrid has no missing results in E2

## 2026-12-21: embedded ada-002, 3-small and 3-large via OpenRouter, $3.17 total. Full-index nDCG@10 as above.