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

## 2026-12-22: what the saved results already say (E1 and E4 files, nothing new run)
- Straight line: under a random order dual_tail sits at stale + p * (full rebuild - stale). All 72
  mid-migration stages are within 0.01 nDCG@10 of it (mean -0.0014, worst -0.0098, best +0.0054).
  Makes sense: a relevant doc is ranked by the new model with probability p, by the old one otherwise.
- RRF: exactly half of the top 10 is migrated docs in every single run, whatever p is. No doc is in both
  lists, so RRF just alternates between them. It's below the old index at 65 of 72 stages (worst
  -0.169) and 0.079 below the line on average.
- So with a random order, no calibrated merge can beat the line by much. E5 tries to get above it, E6
  asks what it costs in memory.
- Correction to the RQ2 notes above: "gone by ef=400" was the average over all p. At p = 0.05 the gap
  between translated and native recall is still there at ef=400: 0.081 on FiQA -> bge (native 0.885)
  and 0.024 on NFCorpus -> bge (native 0.961).

## 2026-12-22: pilot for E5, E6 and the RQ2 follow-up
Run by Claude in its own sandbox while writing the code, not on my machine. Data: SQuAD (21k
paragraphs, 3,000 questions), which isn't one of my test datasets. Three pairs: MiniLM -> bge-small,
and a small static model (potion-base-32M) -> MiniLM and -> bge-small.
- Ranking by both models' scores (70% new, 30% old) beat the full rebuild on 3 of 3 pairs, by 0.021 to
  0.029. The 30% was fixed here and doesn't get tuned on BEIR.
- MiniLM -> bge: with that, 20-40% of the docs re-embedded already matched the finished rebuild.
- Putting docs that past queries used first helped when the test queries ask about the same docs, and
  not when they don't.
- Migrated docs' old vectors as codes, 32x smaller (48 bytes for MiniLM): with the line fitted in two
  steps it costs 0.003 to 0.008 on MiniLM -> bge and up to 0.014 on the other two. In one step it's a
  disaster (dual_tail 0.740 -> 0.611 at p = 0.8).
- After the migration, re-ranking the new index's top 100 with those codes beat the full rebuild on 3 of
  3 pairs (+0.009 to +0.026).
- RQ2: vector length and number of in-links don't explain the lost native docs. Being cut off does.
  Take a query's exact top efSearch and only the links among those docs: every doc HNSW missed, native
  or translated, had no path to it from the main part (100% of the misses at efSearch 100, 200 and 400).
  It has to be so: when the search stops, the links of every doc on its list have been checked.
Careful: SQuAD questions are written for one paragraph, so it's an easy case. Expect less on BEIR.

Related work for these (searched 22 Dec, from abstracts and summaries, to read before citing):
- Cut off: Hua et al. (Proc. ACM Manag. Data 3(6), Dec 2025, doi 10.1145/3769783) already prove that a
  search finds whatever its results link to inside the query's nearest neighbours. So the explanation
  is theirs. Applying it to an index that holds two model versions is mine.
- ResGraph (Gu et al., arXiv 2609.23036) builds the new graph faster from the old one. It doesn't
  serve queries in between.
- Averaging two rankers' scores is an old idea. I found nobody using it on the migrated docs during a
  migration, or compressing the old vectors that are left behind.

## 2026-12-22: E5, E6, RQ2 follow-up and Quora predictions (before running)
E5, 12 pairs:
1. Every doc re-embedded and ranked by both models beats the full rebuild on at least 10 of 12 pairs.
2. Random order: dual_fused has a higher AUC than dual_tail on at least 10 of 12 pairs.
3. On the 5 pairs where the upgrade gains less than 0.02 (SciFact and NFCorpus -> MPNet, all three
   -> 3-small), dual_fused matches the full rebuild by p = 0.6 on at least 4.
4. The demand order helps dual_tail significantly on at most 3 of 12 pairs, because BEIR's train and
   dev queries mostly ask about other docs than the test queries. If anywhere, on NFCorpus.
5. Under the demand order dual_tail_unpaired is significantly below dual_tail on at least 8 of 12.
E6, FiQA, 4 pairs:
6. Two lines, 16x codes: at most 0.005 below full precision at every stage.
7. One line, 32x codes: more than 0.02 below full precision at p = 0.8 on at least 3 of 4 pairs.
8. After the migration, re-ranking with 32x codes beats the full rebuild on at least 3 of 4 pairs.
RQ2 follow-up:
9. At least 95% of the docs HNSW misses are cut off, and at p = 0.05 native docs are cut off at least
   twice as often as translated ones on all three bge pairs.
Quora, 523k docs, MiniLM -> bge, 2,000 queries:
10. dual_tail within 0.01 of the straight line at every stage, dual_rrf below the old index at every stage.

## 2026-12-22: E5, E6 and RQ2 follow-up results
Shared rows match E4 exactly (864 rows per migration, max difference 0). All 18 baselines match the
published scores within 0.2 points.

How the predictions did:
1. Wrong. Both models' scores beat the full rebuild on 8 of 12 pairs, not 10. Significantly better on
   6, significantly worse on 1 (FiQA -> 3-large, -0.014).
2. Wrong. dual_fused beats dual_tail in AUC on 8 of 12, not 10.
3. Wrong. On the small-gain pairs it caught the rebuild by p = 0.6 on 2 of 5, not 4.
4. Half right. The demand order helped dual_tail significantly on 2 of 12. But on FiQA, not NFCorpus.
5. Wrong. dual_tail_unpaired is significantly worse than dual_tail on 6 of 12, not 8 (below it on all 12).
6. Right. Two lines, 16x codes: at most about 0.004 below full precision at every stage.
7. Right, on 4 of 4. One line, 32x: 0.13 to 0.19 below at p = 0.8.
8. Wrong. Re-ranking with 32x codes is above the rebuild on 2 of 4 and not significantly.
9. Right. 99.7% of the 4,305 docs HNSW missed were cut off. At p = 0.05 native docs are cut off
   more than twice as often as translated ones on all three bge pairs.
10. Quora: not run yet.

What I take from it:
- The SQuAD pilot was too optimistic, as feared. Whether the old model's scores help depends on how
  much better the new one is: above the rebuild on 7 of 7 pairs where the upgrade gains up to 0.035,
  and on 1 of 5 where it gains more.
- The demand order is the opposite case. It's worth most when the upgrade is big. FiQA -> 3-large:
  84% of the gain is back with 40% re-embedded (38% with a random order). FiQA -> MPNet: 75% against 37%.
  So for RQ3: the order can matter a lot, just not the coverage order I started with.
- Careful with the demand order early on: on FiQA -> bge, dual_tail is 0.011 below the old index at
  p = 0.05 and 0.1.
- Codes: 16x is the smallest size that costs next to nothing. At 32x about two thirds of the benefit after
  the migration is gone.
- About 13 of the 4,305 misses weren't cut off. My guess, not checked: those searches never got to the main
  part of the query's neighbourhood.
- 14_cost.py was run while I was using the PC, so its latencies don't count. (At p = 0.05 the new index
  took longer than at p = 0.2, although it's smaller.) Memory and nDCG don't depend on that.

## 2026-12-22: E7 predictions (before running)
E7 picks the old model's weight on past queries with known answers, using only the 20% migrated so far,
and puts it together with the demand order. I came up with it after seeing E5 on the same test queries,
so Quora, which I haven't touched, is the real check.
11. Everything re-embedded: the tuned weight is never significantly below the full rebuild on the 12
    pairs, and above it on at least 9.
12. It picks 0 or 0.1 on FiQA -> MPNet and FiQA -> 3-large.
13. The whole recipe has a higher AUC than dual_tail with a random order on at least 10 of 12 pairs.
14. Quora: the tuned weight is above the full rebuild, and the recipe's AUC is above dual_tail with a
    random order.

## 2026-12-23: E7, Quora and latency results
Ran overnight with the PC left alone. Rows that E1, E4, E5, E6 and E7 share are identical (max
difference 0), on Quora too.

How the predictions did:
10. Right. On Quora dual_tail is never more than 0.0072 off the line. RRF is 14 to 20% below the old
    index at every stage.
11. Right, barely. The tuned weight is never significantly below the full rebuild, and above it on 9 of
    12, but on FiQA -> MPNet only by 0.0001. Significantly above on 4.
12. Right. 0.1 on both.
13. Right, on 12 of 12.
14. Right. Tuned weight +0.0017 over the rebuild (not significant), recipe's AUC +0.0035 over dual_tail
    with a random order (significant).

What I take from it:
- With popular docs first, merging from the first doc on is a mistake. On Quora it's significantly below
  the old index at p = 0.05 and 0.1 (-0.008), on FiQA -> bge 0.011 below. At p = 0.05 to 0.2, migrated
  docs get more of the top 10 than either model alone would give them on 37 of 39 stages. They were picked
  because the old model scores them high, so a line fitted on them probably puts all the other docs too low.
- So keep the old index until 20% is done and only then switch (20_recipe.py, no new runs needed). That's
  the first stage where the recipe is above the old index on all 13 pairs. From there it's above it at 52
  of 52 stages, significantly at 35. I came up with this after seeing the results, so it doesn't count as
  a prediction.
- Choosing the weight from few labels is risky when the upgrade is big. With 50 labelled queries, 42% of
  draws lose more than 0.005 on SciFact -> 3-large and on FiQA -> 3-large.
- Weaviate says their fusion gets up to 4.6% below the line on Quora with the same two models. My version
  of it: 4.6%. Good sign that I built it right.
- Latency on Quora at p = 0.5: dual_tail 1.38 ms on one core (one search: 0.44), 0.54 with the searches side
  by side. 14_cost.py printed how long encoding a query takes but never saved it. Fixed, to be rerun.

## 2026-12-23: who wins RRF's ties
- Weaviate's RRF loses 36% on Quora, mine 20%. Probably because of ties. The best doc of the old index and
  the best doc of the new one have the same RRF score, and nothing says which goes first. Mine stayed tied,
  so pytrec_eval broke them by doc id, which is as good as random.
- It matters a lot. SQuAD (the pilot data, run by Claude in its sandbox again), MiniLM -> bge, p = 0.05,
  compared with the old index: old list first -7%, by doc id -20%, new list first -34%.
- So part of "RRF is up to 0.17 below the old index" is bad luck with ties, in all of E1 to E7. The fair
  comparison is RRF at its best: ties go to the bigger side. 19_rrf_ties.py runs it on all pairs.
- On SQuAD, RRF at its best is still significantly below dual_tail at 18 of 18 stages.

Two fixes for the early dip, tried on SQuAD in the same sandbox and dropped:
- 5% random docs first, then popular ones, line fitted on the random ones only. Worse at most stages: 1,048
  docs are too few to show what the top of the ranking looks like.
- Weighting migrated docs by one over their chance of being migrated. Migrated docs' share of the top 10
  gets close to right (0.21 to 0.19, should be 0.18), but nDCG@10 gains 0.003 at most, and only below 20%.
  So the skewed sample is real but it isn't the whole reason for the dip.

## 2026-12-23: predictions for the last runs (before running)
RRF at its best, 12 pairs, 72 stages:
15. Never significantly better than dual_tail, significantly worse at 50 stages or more.
16. Below the old index at 40 stages or more.
17. Quora, p = 0.05, new list first: 33 to 39% below the old index. That would explain Weaviate's 36%.
Cautious weight (the smallest one within one standard error of the best):
18. With 50 labelled queries, at most 20% of draws lose more than 0.005 on any pair (picking the best one:
    42% at worst).
After this I stop running things and write the paper.

## 2026-12-23: the last runs
RRF by doc id gives the same per-query scores as before (all 103,512, max difference 0).

How the predictions did:
15. Right. RRF at its best is never better than dual_tail, and significantly worse at 72 of 72 stages.
16. Right. Below the old index at 64 of 72 stages, significantly at 49. Significantly above at 4: FiQA ->
    MPNet and FiQA -> 3-large at p = 0.6 and 0.8.
17. Right, just. With the new list first, RRF is 33.4% below the old index on Quora. So who wins ties
    explains most of Weaviate's 36%.
18. Right. 10% of draws at worst (SciFact -> 3-large), against 42% when the best weight is taken.

What I take from it:
- RRF loses less than I had it down for: up to 0.086 below the old index, not 0.17. But it's below
  dual_tail everywhere, 0.045 on average, and never gets to 95% of the rebuild before p = 1. Every
  comparison with RRF in the paper should be with RRF at its best.
- The cautious weight is the one to recommend. With all the labels it does at least as well as the full
  rebuild on all 13 pairs (+0.0078 on average, against +0.0069 for the best weight), and it picks 0 on all
  three -> 3-large pairs.
- Encoding a query on the CPU: MiniLM 8.5 ms, bge-small 17.0 ms, MPNet 42.5 ms. The extra searches take about
  1 ms, so running a second model is what costs.
- No more experiments. Next is the paper.

## 2026-12-23: for the paper, from results I already had
21_paper_numbers.py prints every number in the paper and the file it comes from. New ones:
- Single queries: the full rebuild gives 32% of the queries a better nDCG@10 than the old index and 19% a
  worse one (mean of 13 pairs). The recipe: 26% and 13% with 40% re-embedded, 32% and 14% at the end. So the
  old model's opinion saves some of the queries the new model would have hurt.
- Recall@100 can't depend on RRF's ties (it's always 50 docs from each list), and RRF is still below the
  old index at 49 of 72 stages. dual_sized does well there: within 0.012 of the line. So if a re-ranker
  takes over the top 100, merging by rank can be enough, as long as the list sizes are counted in.
- The example in the introduction is from the SQuAD pilot. Best paragraph per question, median score: MiniLM
  0.62, bge 0.73. Random paragraph, mean score: 0.02 and 0.40.
- On Quora dual_tail is a little below the old index up to p = 0.4, by 0.0044 at most. Not significant after
  Holm, but two of the six raw p-values are 0.03. One more reason to wait until 20% is done.

## 2026-12-23: checking the paper
Claude compared the draft with what 21_paper_numbers.py prints on my machine: 110 numbers in 73 places, all the
same. The RRF ones had been copied from output with three decimals, and they hold too.
Two things in the draft were wrong anyway, and are fixed:
- It said that all experiments ran on my computer. The SQuAD pilots didn't, Claude ran those in its sandbox.
  The AI statement says so now.
- "16 times smaller" meant the code alone, but "28 times smaller" included PQ's codebook. Counted the same way
  it's 16 and 32.
The example on the first page (0.62 against 0.73) was from the SQuAD pilot too. 22_score_scales.py measures the
same thing on my own datasets, and one of those took its place: ada-002 -> 3-large on FiQA. A random document
scores 0.72 on average with ada-002, and the best match 0.64 in the median with 3-large. So without a
calibration, an average document that isn't migrated yet beats the best one that is. It's the same on SciFact
(0.73 and 0.62) and NFCorpus (0.72 and 0.50).

## 2026-12-31: last check against the results
Went through the paper, the README and these notes once more, with the files in results/ next to them.

- The E2 prediction of 21 December never got its outcome: HELD. It was about NFCorpus and FiQA in the MiniLM
  migration. Nothing is missing there, and dual_tail_hybrid is at most 0.0036 from exact search. In the OpenAI
  migration, which came later, it's up to 0.0077 away (FiQA, efSearch = 100).
- All 28 predictions, the way the paper counts them: 18 right, 5 partly right, 5 wrong.
  - Right: NFCorpus 1 and 2, E2, ada-002 2 and 3, E4 2, and nos. 6, 7 and 9 to 18.
  - Partly: NFCorpus 3 (not with the low-rank adapter), ada-002 1, E4 1 and 3, and no. 4.
  - Wrong: nos. 1, 2, 3, 5 and 8.
- The index building times in the 21 December notes are from E2's first run. In the rerun, which is what's in
  results/, rebuilding the mixed index takes 90-94 s and adding to the new one 2-19 s (FiQA -> 3-large).
- Breaking RRF's ties by doc id beats "the bigger side first" at 5 of 72 stages, by 0.0033 at most. The paper
  said 4, because one of the five is only 0.00006.

Said too strongly before, in the README or in a draft of the paper:
- dual_tail never worse than the old index: never significantly. It's below it at 10 of 72 stages, by 0.0043 at
  most.
- A reference set as good as the migrated docs: only on BEIR. On Quora the z-score version is up to 4.6% below
  the line, dual_tail 0.8%.
- Codes for free: 16x codes cost up to 0.0043 on FiQA and 0.0029 on Quora, and I only tried p = 0.1, 0.4 and 0.8.
- Little to gain before 20%: not on the two biggest upgrades. With popular docs first, dual_tail is already 0.021
  (FiQA -> MPNet) and 0.031 (FiQA -> 3-large) above the old index at 10%.

And one thing I hadn't written down: E2 has dual_tail but not dual_fused, which the recipe uses. dual_fused only ran
on HNSW for the latency numbers (14_cost.py). On FiQA it's within 0.0063 of exact search there.

Two quick checks on the pilot data (SQuAD, the same three pairs, run by Claude in its sandbox like the other pilots):
- The recipe on HNSW, set up like E2. With efSearch = 100 it's at most 0.0071 below exact search, with 400 at most
  0.0007, and it's above the old index at all 12 stages from 20% on.
- dual_tail's line fitted on 25, 50 or 200 scores instead of 100. The AUC changes by 0.0014 at most. With 10 scores
  it's 0.0020, with 400 it's 0.0040.
BEIR is next.

## 2026-12-31: the recipe on HNSW, and how many scores for the line (BEIR)
Ran 23_last_checks.py, 8 minutes for all 12 pairs. No predictions this time. With exact search the recipe gives
E7's numbers again and 100 scores give E1's (max difference 0 for both).

The recipe on HNSW, set up like E2, with efSearch = 100 / 200 / 400:
- At most 0.0069 / 0.0016 / 0.0011 below exact search, and 0.0008 / 0.0002 / 0.0000 on average.
- Above the old index, which is on HNSW too, at 48 of 48 stages from 20% on. By 0.0038 at least.
- Where the old index is over 5% behind, p* is 0.2 to 0.6, the same range as with exact search.
- Up to 20% / 13% / 6% of the results are missing. In E2 nothing was missing at any stage, with indexes built the
  same way, the same filter sizes and the same rule for scanning, so it has to be the order. With popular docs
  first, the filter depends on the queries. Probably the docs near a query are mostly migrated early, so later on
  the walk meets few that aren't (Lecture 8 calls that negative correlation). nDCG@10 barely notices.
  21_paper_numbers.py prints the missing share per stage now.

The line fitted on 10 to 400 scores instead of 100 (exact search, random order, 3 seeds):
- The AUC changes by 0.0022 at most with 25 to 200 scores, and by 0.0037 at most with 10 or 400.
- Too many is worse than too few. With 400 the worst stage is 0.022 below the straight line, with 10 it's 0.010,
  the same as with 100. The line is there for the top 10, and the 400th best score is far away from that.

Both used to be limitations in the paper. They're results now.

## 2026-12-31: corrections after a review
Had the paper reviewed by ChatGPT. Claude then checked its points against results/, the code and the sources. The
main counts all hold. These points were right and are fixed in the paper:

- Pages of the Drift-Adapter paper: 15938-15949, as printed on it. I had 15949-15960 from the DOI registry.
- E0 differs from Drift-Adapter in three ways (corpus size, number of queries, the MLP's skip), and I never tested
  what that changes. And the adapters only match the published speed in batches. One query at a time they take 37,
  101 and 239 us.
- Cost table: "in parallel" is worked out (slowest search plus merging), not measured. "One search" was only timed
  on the finished rebuild, not on a mixed index.
- The unreachable nodes of Xiao et al. have no incoming link at all. Mine are cut off from the query's other top
  results, which is less strict.
- The tie rule moves nDCG@10 by up to 0.242 on Quora. The 0.2 in the paper was BEIR's 0.198.
- SciFact has no dev queries and Quora no training queries.

Also new in the paper:
- At its p* the recipe has 95% of the rebuild's quality, but only 36 to 94% of the gain (80% in the median).
- Over the 52 stages from 20% on, the recipe's median gain is 0.019.
- RRF is below the old index at 70 of 78 stages even with the best of the tie rules at every single stage.
