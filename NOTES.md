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