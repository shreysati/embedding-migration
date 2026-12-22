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

## 2026-12-21: ada-002 migration, embedding and results

Embedded SciFact, NFCorpus and FiQA with ada-002, text-embedding-3-small and
text-embedding-3-large through OpenRouter. Total cost $3.17 (estimate was $3.62).

Full-index nDCG@10 (exact search):
- ada-002: SciFact 0.729, NFCorpus 0.371, FiQA 0.444
- 3-small: SciFact 0.732, NFCorpus 0.384, FiQA 0.449
- 3-large: SciFact 0.777, NFCorpus 0.421, FiQA 0.551

Ran E1 (Procrustes only, 3 seeds), significance tests and E2 with --old-model ada002.

Prediction outcomes (prediction committed before running):
1. "dual_tail never more than 0.005 below stale": PARTLY FAILED.
   - Holds when averaged over seeds (worst -0.004, SciFact -> 3-small).
   - Fails for single runs: SciFact -> 3-small, seed 2, is 0.010-0.018 below stale from p = 0.2 on.
   - Non-inferiority (95% CI above -0.005) confirmed at only 25 of 36 stages; 9 of the 11 misses are SciFact.
   - Likely reason: 3-small barely beats ada-002 (+0.003 on SciFact) and they share 61% of each top 10,
     so dual_tail merges two equally good rankings and some orders lose a little on 300 queries.
2. "dual_tail top10_from_m within 0.05 of p": HELD at every stage.
3. "dual_tail_hybrid has no missing results in E2": HELD. Plain dual_tail on HNSW failed at p = 0.05
   again (-0.03 to -0.047 vs stale); the hybrid's worst was -0.002.

Not predicted:
- Query adapter beats stale on ada -> 3-large (up to +0.03 on NFCorpus, +0.017 on FiQA). It never did
  from MiniLM, so the E0 "agreement ceiling" is not a hard limit.
- Calibrated mixed index ties dual_tail on ada -> 3-large (FiQA differences <= 0.01, not significant),
  and reaches p* = 0.4 on NFCorpus where dual_tail needs 0.8.
- Neighbour agreement is higher for the OpenAI pairs (0.52-0.61) than the MiniLM pairs (0.40-0.52).
- Across all 12 pairs, no other mid-migration strategy is ever significantly better than dual_tail.
- E2 cost on FiQA -> 3-large: rebuilding the mixed index takes 92-98 s per stage; growing the new index takes 3-19 s.

## 2026-12-22: E3 and RQ2 results

E3 (re-embedding order, 3 seeds, both migrations):
- H3 rejected for dual_tail: coverage-first never significantly better than random; significantly worse on FiQA -> 3-large (-0.014 AUC).
- Stratified vs random: no significant difference in any of 36 tests.
- Coverage-first helps translation methods on the MiniLM migration, smaller corpora only:
  mixed_calibrated +0.061 (SciFact->bge), +0.020 (NFCorpus->bge), +0.011 (NFCorpus->MPNet), all significant;
  query adapter worse on FiQA->bge (-0.013, significant). Almost no effect on the OpenAI migration.
- Coverage-first lowers average coverage (FiQA p=0.05: 0.484 vs 0.545 random) but raises worst-5% coverage
  (FiQA p=0.4: 0.565 vs 0.475), as expected for farthest-first (k-center).

RQ2 (mixed index, HNSW recall of exact top 10, ef=100, MiniLM):
- H2 rejected. The minority group is harder to find: native 0.932 vs translated 0.981 at p=0.05;
  native 0.991 vs translated 0.987 at p=0.8. Gone by ef=400; negligible for OpenAI models (0.997 vs 0.999).
- E2 rerun reproduced all earlier numbers exactly.