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
- Baselines: all 9 dataset/model pairs match MTEB (7 of 9 identical to 2 decimals; largest gap
  0.05 points on MTEB's 0-100 scale, bge-small on FiQA).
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
- All nine match the MTEB leaderboard within 0.0017 (MTEB: ada-002 72.75 / 36.97 / 44.41,
  3-small 73.37 / 38.33 / 44.91, 3-large 77.77 / 42.07 / 55.0).

Ran E1 (Procrustes only, 3 seeds), significance tests and E2 with --old-model ada002.

Prediction outcomes (prediction committed before running):
1. "dual_tail never more than 0.005 below stale": PARTLY FAILED.
   - Holds when averaged over seeds (worst -0.004, SciFact -> 3-small).
   - Fails for single runs: SciFact -> 3-small, seed 2, is 0.010-0.017 below stale from p = 0.1 on
     (0.006 at p = 0.05, worst -0.017 at p = 0.6).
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
- Per pair it's only bge. Translated minus native recall at p=0.05: FiQA->bge +0.123,
  NFCorpus->bge +0.134, SciFact->bge +0.030. It shrinks as p grows and flips slightly by
  p=0.6-0.8 on FiQA and NFCorpus (-0.007 to -0.012). MPNet pairs stay within 0.006, OpenAI
  pairs within 0.014, and the full rebuild on the same split within 0.009.
- So "the minority group is harder to find" only holds for bge, and mostly when the native
  docs are the minority. Guess: bge's native vectors and the translated ones (not
  renormalized) sit in different places, so the few native nodes are badly connected.
  To check: vector norms and level-0 in-degree, native vs translated.
- E2 rerun reproduced all earlier numbers exactly.

## 2026-12-22: E0 full run (5 seeds), recorded late
- R@10 ARR: stale 0.546, Procrustes 0.500, low-rank 0.308, MLP 0.482 (paper: 0.974 / 0.983 / 0.992).
  Seeds barely matter (std at most 0.002).
- Procrustes ends up below stale here; in the 1-seed sample it was just above (0.535 vs 0.520).
- Recall vs old model's own neighbours: stale 0.991, adapters 0.34-0.53.
- Batched latency 3.1 / 2.6 / 7.1 us per query (paper 3.1 / 4.7 / 8.0).

## 2026-12-22: E1 results for the MiniLM migration and the NFCorpus prediction, recorded late
E1 (exact search, 3 seeds, Procrustes / low-rank / MLP adapters):
- dual_tail is never more than 0.0041 below stale in any single run (0 of 108 runs below -0.005).
  Averaged over seeds, the worst is -0.0009.
- dual_tail top10_from_m within 0.031 of p at every stage.
- Query adapter never beats stale: 0 of 108 runs for each adapter
  (closest: Procrustes -0.022, MLP -0.041, low-rank -0.154).
- dual_rrf is as much as 0.151 below stale.
- mixed_calibrated (Procrustes) is below dual_tail in every run, by 0.004 or more.
- dual_tail p* (sustained >= 95% of full rebuild): SciFact->MPNet 0, NFCorpus->MPNet 0.1,
  NFCorpus->bge 0.4, SciFact->bge 0.6, FiQA->bge 0.6, FiQA->MPNet 1.0.
- Significance vs stale: better at 11 of 36 stages, never worse; non-inferior
  (95% CI above -0.005) at 34 of 36.

NFCorpus prediction outcomes (prediction committed before running):
1. "dual_tail never more than 0.005 below stale": HELD (worst single run -0.0024).
2. "dual_tail top10_from_m within 0.05 of p": HELD (worst 0.020).
3. "plain mixed with bge-small: top10_from_m near 1.0": HELD for Procrustes (0.99-1.00)
   and MLP (0.94-0.99). Not for low-rank, which drops to 0.22-0.47 from p = 0.1.

## 2026-12-22: code review and related work
- Leak test now covers every strategy, exact and HNSW (tests/test_no_leaks.py). Wrecking the
  B vectors of unmigrated docs changes nothing except full_rebuild.
- E3's random-order rows match E1 exactly (max difference 0); E2's exact references match E1 seed 0.
- Concurrent work (Nov-Dec 2026):
  - PoTAS (Byun, Chang, Moon, arXiv 2611.39198): tail alignment for mixed old/new databases,
    partition-aware depths, no paired items, needs a backward adapter. Image-text, not BEIR.
  - Weaviate "reference z-score fusion" (blog, 2 Dec): z-scores from each query's top-50 scores
    over a 5,000-doc reference set embedded with both models.
  - When the Bill Falls (Zhao et al., arXiv 2611.20702): adapters rarely beat the old model;
    no score fusion.
  - HVMap (Lim et al., VLDB 2027): vector DBs with disjoint subsets, learned mapping.
- So dual_tail isn't new on its own. What's mine: the migrated docs as a free paired
  calibration sample (the old index stays whole), filtered HNSW, 12 pairs on BEIR. E4 tests
  the first of these.

## 2026-12-22: E4 predictions (before running)
E4 asks where the calibration sample comes from: kept (dual_tail, dual_calibrated use the
migrated docs), bought (dual_refz, dual_tail_ref use a fixed reference set R: 10% of the
corpus, or 5,000 docs for FiQA) or none (dual_tail_unpaired). Orders: random, coverage-first,
clusters (10 k-means clusters migrated one after another).
Before running, I expect:
- Random order: dual_refz, dual_tail_ref and dual_tail_unpaired within 0.005 AUC of dual_tail
  on at least 10 of 12 pairs.
- Clusters order: dual_tail_unpaired's mean |share gap| at least doubles vs random, and it is
  significantly below dual_tail on at least 6 of 12 pairs. dual_tail's and dual_refz's mean
  |share gap| change by less than 0.02.
- bge pairs: dual_calibrated has the lowest AUC of the five calibrated methods (everything
  except dual_rrf) under every order.

## 2026-12-22: E4 results
Both migrations, 3 orders, 3 seeds. dual_tail with the random order matches E3 exactly
(144 rows per migration, max difference 0). AUC = area under nDCG@10-vs-p, per query,
minus dual_tail's.

Prediction outcomes:
1. "Random order: dual_refz, dual_tail_ref and dual_tail_unpaired within 0.005 AUC of dual_tail
   on at least 10 of 12 pairs": PARTLY FAILED.
   - dual_tail_unpaired 12 of 12, dual_tail_ref 10 of 12, dual_refz only 9 of 12.
   - dual_refz misses are all SciFact: ->bge -0.0056, ->3-small -0.0054, ->3-large -0.0085.
2. Clusters order: HELD, all parts.
   - dual_tail_unpaired's mean |share gap| goes 0.006 -> 0.021 (MiniLM) and 0.005 -> 0.032 (ada).
   - It is significantly below dual_tail on 12 of 12 pairs (-0.006 to -0.031 AUC, worst on FiQA).
   - dual_tail's and dual_refz's mean |share gap| change by 0.006 at most.
3. "bge pairs: dual_calibrated lowest under every order": PARTLY FAILED. True for random and
   coverage-first (6 of 6), but under clusters only on FiQA. On NFCorpus and SciFact
   dual_tail_unpaired is lower.

What it says:
- With a random order you don't need paired docs: dual_tail_unpaired is within 0.0024 of
  dual_tail on every pair. The pairs matter once the order is not random.
- Under clusters, dual_tail_unpaired drops well below the old index (FiQA ada->3-small: about
  0.045 below stale at p = 0.4, mean of 3 seeds). dual_tail stays within 0.003 of stale or above it.
- Kept vs bought: dual_tail beats dual_refz in 32 of 36 comparisons, but by little (mean
  0.001-0.004 per order) and only 3 are significant. Treat them as about equal.
- Nothing is significantly better than dual_tail in any of the 180 tests.
- Under coverage-first, dual_tail_unpaired has its biggest share gap (0.050 / 0.079) but is only
  significantly worse on 1 of 12 pairs, so a share gap doesn't always cost nDCG.

Limits:
- "Free" means no extra embedding calls. dual_tail still has to keep the old vectors of every
  migrated doc; dual_refz only keeps R's.
- dual_tail_unpaired is not PoTAS (no adapter, no training), so this says nothing about PoTAS itself.
