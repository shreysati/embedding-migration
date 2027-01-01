# Embedding Migration

How do you keep vector search good while the documents are still being re-embedded?

When a vector database switches embedding models, every document has to be re-embedded and the
index rebuilt. On a big collection that takes days. Until it's done, some documents have new
vectors, the rest only have old ones, and scores from the two models can't be compared. On FiQA, a
random document scores 0.72 on average with `text-embedding-ada-002`, and the best match for a question
only 0.64 with `text-embedding-3-large`. This project measures what to do in the meantime, on 13 migrations:
three BEIR datasets with two old models and two upgrades each, and Quora with 523,000 documents.

Course project for CSC2508 (University of Toronto). This is the code, the results and the lab notebook
behind the report *Keeping Old Vectors: Hybrid Query Serving during Embedding Model Migration*.

![Quality at every stage of 12 migrations](figures/paper_curves.png)

*nDCG@10 compared with leaving the old index alone, as more of the corpus gets re-embedded.
Black dashes: a straight line from the old index to the finished rebuild.*

## What I found

- **Reciprocal rank fusion is the wrong way to merge the two indexes.** Keeping an old and a new
  index and merging them with RRF is a common default. But no document is in both lists, so RRF just
  alternates between them, and half of every top 10 comes from the migrated documents even when
  they're 5% of the corpus. Even with ties broken in its favor it's below the old index alone at 64 of
  the 72 mid-migration stages (70 of 78 with Quora), and below a calibrated merge at all of them.
- **Merging by calibrated scores puts you on a straight line.** With 40% of the documents
  re-embedded you get about 40% of the upgrade's gain. All 72 stages are within 0.01 of the line,
  and so are the 6 on Quora.
- **If documents are migrated topic by topic, the calibration needs documents that both models
  have scored.** The migrated ones are exactly that, as long as the old index is kept whole.
  Calibrating without them was significantly worse on 12 of 12 pairs.
- **Query adapters aren't a substitute for re-embedding here.** From MiniLM they never beat the
  old index. From ada-002 they only did for text-embedding-3-large.
- **Which documents go first matters when the upgrade is big.** Starting with the ones past queries
  used, FiQA to text-embedding-3-large has 84% of its gain back with 40% re-embedded, against 38%
  in random order. Starting with the most diverse documents doesn't help.
- **The old vectors are still worth something when the upgrade is small.** Scoring documents with
  both models beats the finished migration on 7 of 7 pairs where the new model is up to 0.035
  better, and on 1 of 5 where it's better by more.
- **Put together, that's a recipe that beat the old index in all 13 migrations.** Re-embed popular
  documents first and keep the old index until 20% is done. Then merge by calibrated scores, and keep
  some of the old model's score, with a weight chosen on past queries. From there it was above the old
  index at all 52 stages, significantly at 35. Where the old index was more than 5% behind, it had 95%
  of the rebuild's quality with 20 to 60% of the documents re-embedded. It works on HNSW as well.
- **The old vectors can shrink 16 times.** Once a document is migrated its old vector can become a
  small code. With the calibration done in two steps, that cost at most 0.0043 nDCG@10 on FiQA and
  Quora.
- **The extra searches are cheap.** On Quora the calibrated merge takes 1.4 ms per query on one core
  instead of 0.4 ms, or 0.5 ms with the searches side by side. Encoding the query with a second
  model costs more: 8.5 to 42.5 ms on the CPU, depending on the model.
- **In one index that mixes real and translated vectors, the real ones are harder for HNSW to
  find** while there are few of them. I expected the opposite. It's almost all bge-small: with 5% of
  FiQA migrated, HNSW finds 81% of the real vectors it should and 93% of the translated ones. The
  missing ones are cut off: no links lead to them from the query's other top results.

## Research questions

- **RQ1 (serving).** At each migrated fraction *p*, which strategy gives the best quality for its
  cost: the old index, a query adapter, two indexes, or one mixed index with translated vectors?
- **RQ2 (index).** In an HNSW index that mixes native and translated vectors, are translated
  documents harder to find than exact search suggests?
- **RQ3 (order).** Does the order of re-embedding change how soon quality comes back?

| | Question | Scripts | Status |
| --- | --- | --- | --- |
| E0 | Does Drift-Adapter's published accuracy hold up? | 04 | Done: accuracy no, speed only in batches |
| E1 | Which strategy is best at each stage? | 05, 06, 07 | Done |
| E2 | Does that hold on HNSW? | 08 | Done |
| E3 | Does the re-embedding order matter? | 10 | Done |
| E4 | Where should the calibration data come from? | 11 | Done |
| E5 | Can a half-finished migration beat the straight line? | 12 | Done |
| E6 | Does a migration need twice the memory? | 13 | Done |
| E7 | Can the old model's weight be chosen, and does the whole recipe work? | 18, 20 | Done |
| Cost | Latency and memory of each strategy | 14 | Done |
| RQ2 follow-up | Why does HNSW lose the native documents? | 15 | Done |
| Scale | Does it hold with 523k documents (Quora)? | 12, 13, 14, 18 | Done |
| RRF ties | How bad is RRF when ties go its way? | 19 | Done |
| Last checks | Does the recipe work on HNSW? How many scores does the line need? | 23 | Done |

`NOTES.md` is the lab notebook, with the predictions that were committed before running things.

## Setup

Needs Python 3.12 (uv installs it) and [uv](https://docs.astral.sh/uv/). A GPU is optional. On
Windows and Linux, PyTorch comes from the CUDA 12.6 wheel index (set in `pyproject.toml`), and
everything also runs on the CPU.

```bash
git clone https://github.com/shreysati/embedding-migration.git
cd embedding-migration
uv sync
uv run pytest
```

The tests use small made-up datasets and a fake encoder, so they download nothing.

## Running it

```bash
# data and embeddings
uv run python scripts/01_download_data.py
uv run python scripts/02_embed.py                       # MiniLM, MPNet, bge-small
uv run python scripts/02_embed.py --kinds log --models minilm      # past queries, for E5
uv run python scripts/03_check_baselines.py

# experiments, MiniLM migration
uv run python scripts/04_reproduce_drift_adapter.py     # E0
uv run python scripts/05_run_e1.py                      # E1
uv run python scripts/07_significance.py
uv run python scripts/08_run_e2.py                      # E2
uv run python scripts/10_run_e3.py                      # E3
uv run python scripts/11_run_e4.py                      # E4
uv run python scripts/12_run_e5.py                      # E5
uv run python scripts/13_run_e6.py                      # E6
uv run python scripts/14_cost.py                        # latency and memory
uv run python scripts/15_mixed_index_diagnosis.py       # RQ2 follow-up
uv run python scripts/02_embed.py --kinds log --models mpnet bge   # past queries again, for E7
uv run python scripts/18_run_e7.py                      # E7
uv run python scripts/19_rrf_ties.py                    # RRF with ties broken every way
uv run python scripts/20_recipe.py                      # the whole recipe, from the saved scores
uv run python scripts/23_last_checks.py                 # the recipe on HNSW, and the line's number of scores

# figures
uv run python scripts/06_plot_e1.py
uv run python scripts/17_paper_figures.py

# for the paper
uv run python scripts/22_score_scales.py                # how far apart two models' scores are
uv run python scripts/21_paper_numbers.py               # its numbers, and the files they come from
```

Results land in `results/`, figures in `figures/`. Every script explains itself at the top of the
file and takes `--help`. Embedding is saved every 5,000 texts, so a run that gets interrupted
picks up where it stopped, and every saved vector is checked for NaNs and unit length.

### The OpenAI migration

The same experiments on a switch many teams made: `text-embedding-ada-002` to
`text-embedding-3-small` and `text-embedding-3-large`, called through
[OpenRouter](https://openrouter.ai).

```bash
set OPENROUTER_API_KEY=sk-or-...                        # CMD, only lasts for this window
uv run python scripts/09_embed_api.py                   # dry run: prices and a cost estimate
uv run python scripts/09_embed_api.py --go              # embeds, stops before --max-dollars (6 by default)
uv run python scripts/09_embed_api.py --kinds log --models ada002 te3small te3large --go
uv run python scripts/05_run_e1.py --old-model ada002 --adapters procrustes
```

`06`, `07`, `08`, `10` to `15`, `18` and `19` take `--old-model ada002` as well. Those results go to
`results/from_ada002/` and `figures/from_ada002/`. `17` and `20` to `23` cover both migrations in one go.
The key is read from the environment and never written to disk. An API model can change behind the same
name, so the cached vectors (with their dates in `info.json`) are the record of what was measured.

### The scale test

```bash
uv run python scripts/01_download_data.py --datasets quora
uv run python scripts/02_embed.py --datasets quora --models minilm bge
uv run python scripts/02_embed.py --datasets quora --models minilm bge --kinds log
uv run python scripts/12_run_e5.py --datasets quora --new-models bge --max-queries 2000 --seeds 1 --tag quora
uv run python scripts/13_run_e6.py --datasets quora --new-models bge --max-queries 2000 --tag quora
uv run python scripts/18_run_e7.py --datasets quora --new-models bge --max-queries 2000 --seeds 1 --tag quora
uv run python scripts/19_rrf_ties.py --datasets quora --new-models bge --max-queries 2000 --seeds 1 --tag quora
uv run python scripts/14_cost.py --dataset quora --max-queries 1000
```

`16_dbpedia_1m.py` is there for anyone who wants to go to 1M documents. It uses OpenAI vectors that
others already paid for and published on Hugging Face (19 GB). I haven't run it.

## The strategies

*A* is the old model, *B* the new one, *M* the migrated documents and *U* the rest.

| Name in the code | What it does | Query encodings |
| --- | --- | --- |
| `stale` | Search the old index, ignore the migration | 1 |
| `full_rebuild` | Everything re-embedded. The target | 1 |
| `query_adapter` | Old index only. The *B* query is mapped into *A*'s space (Drift-Adapter) | 1 |
| `mixed` | One index: real *B* vectors for *M*, *A* vectors translated into *B*'s space for *U* | 1 |
| `mixed_centered`, `mixed_calibrated` | `mixed`, with the translated vectors shifted (and rescaled) so their scores line up with real ones | 1 |
| `dual_rrf` | *A* index over *U*, *B* index over *M*, merged with reciprocal rank fusion | 2 |
| `dual_rrf_all_a` | The same, but the *A* index still returns every document | 2 |
| `dual_sized` | Merged by estimated overall rank: rank ÷ share of the corpus the list covers | 2 |
| `dual_calibrated` | Merged by score, after matching each query's mean and spread over a sample of *M* | 2 |
| `dual_tail` | Merged by score, after fitting a line through the top 100 of each model's ranking of *M* | 2 |
| `dual_tail_hybrid` | `dual_tail` on HNSW, scanning a filtered list exactly when it's under 10% of the corpus | 2 |
| `dual_tail_unpaired` | `dual_tail` without documents scored by both models (E4) | 2 |
| `dual_refz`, `dual_tail_ref` | Calibrated on a separate reference set embedded with both models (E4) | 2 |
| `dual_fused` | `dual_tail`, with migrated documents ranked by both models' scores (E5) | 2 |

`dual_tail` is the main one. For each query it searches *M* with both models (the old index still
has *M*'s old vectors), pairs the *r*-th best *A* score with the *r*-th best *B* score for
*r* = 1 to 100, and fits a line through those pairs. The line moves *U*'s scores onto *B*'s scale,
and the two lists can be merged. It needs no labels and one extra search. 100 isn't a magic number: with
25 to 200 scores, the area under nDCG@10-vs-*p* changes by 0.0022 at most (`23_last_checks.py`).

Two groups worked on the same problem at the same time and came to similar merges:
[PoTAS](https://arxiv.org/abs/2611.39198) and Weaviate's reference z-score fusion (both late 2026).

The paper uses plainer names: `dual_tail` is *tail calibration*, `dual_fused` *both models' scores*, `dual_sized`
*scaled ranks*, `dual_calibrated` *mean and spread*, and `dual_tail_unpaired` *no shared documents*. The `demand`
order is *popular-first* and `clusters` is *topic by topic*.

## Experiments

**How a migration is simulated.** An order over the documents is fixed first. At stage *p* the
first ⌈*pN*⌉ documents are migrated, so later stages contain earlier ones. Stages: *p* = 0, 0.05,
0.1, 0.2, 0.4, 0.6, 0.8, 1. Orders are random with 3 seeds unless it says otherwise. Quality is
nDCG@10 against the BEIR labels, with Recall@100 on the side.

**Statistics.** Strategies are compared query by query: scores are averaged over seeds, then a
paired randomization test (10,000 rounds), a 95% bootstrap interval, and Holm correction over the
whole table. "Non-inferior" means the interval stays above −0.005, a margin set before the first
test.

### E0: Drift-Adapter on AG News

Follows Vejendla (2025), MiniLM to MPNet: 120,000 AG News articles as the database, 7,600 test
articles as queries, HNSW on the MiniLM vectors, and adapters that map MPNet queries into MiniLM
space. ARR is the adapter's recall@10 divided by what MPNet gets on its own index. 5 seeds.

| Method | ARR | Paper's ARR | Batched latency per query |
| --- | --- | --- | --- |
| MiniLM queries, no adapter | 0.546 | – | – |
| Procrustes | 0.500 | 0.974 | 3.1 µs |
| Low-rank affine | 0.308 | 0.983 | 2.6 µs |
| Residual MLP | 0.482 | 0.992 | 7.1 µs |

In batches the speed matches the paper, but one query at a time takes 37 to 239 µs here. The accuracy
doesn't match at all. Every adapter does worse than plain MiniLM search. An adapter moves the query, but
the documents are still MiniLM vectors, and on AG News the two models only share about half of each
query's top 10. (It isn't a hard limit: in E1 the adapter does beat the old index for ada-002 to 3-large.)

What had to differ from the paper: it says 1M items and 10,000 queries, but AG News only has 120,000
training and 7,600 test articles. Its MLP adds the input to the output, which needs equal dimensions, so
here the skip is a learned linear layer (384 and 768 dimensions). I haven't tested how much these
differences matter.

### E1: serving strategies, exact search

*p*\*: the smallest share of documents after which a strategy stays at 95% or more of the full
rebuild's nDCG@10. "–" means it doesn't get there before the end. Adapters are Procrustes.

| MiniLM migration | SciFact → MPNet | SciFact → bge | NFCorpus → MPNet | NFCorpus → bge | FiQA → MPNet | FiQA → bge |
| --- | --- | --- | --- | --- | --- | --- |
| `stale` | 0 | – | – | – | – | – |
| `query_adapter` | – | – | – | – | – | – |
| `mixed_calibrated` | 1.0 | 1.0 | 0.8 | 1.0 | 1.0 | 1.0 |
| `dual_rrf` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| `dual_calibrated` | 0 | 0.8 | 0.2 | 0.8 | 1.0 | 1.0 |
| `dual_tail` | 0 | 0.6 | 0.1 | 0.4 | 1.0 | 0.6 |

| OpenAI migration | SciFact → 3-small | SciFact → 3-large | NFCorpus → 3-small | NFCorpus → 3-large | FiQA → 3-small | FiQA → 3-large |
| --- | --- | --- | --- | --- | --- | --- |
| `stale` | 0 | – | 0 | – | 0 | – |
| `query_adapter` | 0.4 | 0.6 | 0.4 | 0.4 | 1.0 | – |
| `mixed_calibrated` | 0.4 | 0.6 | 0.4 | 0.4 | 0.8 | 0.8 |
| `dual_rrf` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| `dual_calibrated` | 0 | 1.0 | 0 | 0.8 | 0 | 1.0 |
| `dual_tail` | 0 | 0.6 | 0 | 0.8 | 0 | 0.8 |

A *p*\* of 0 means the old model was already within 5% of the new one, so there wasn't much to win.
`dual_rrf` needs 1.0 everywhere even at its best (see below).
Mid-migration, no other strategy is significantly better than `dual_tail` in any of 288 tests, and
`dual_tail` is significantly better in 208. Against the old index it's significantly better at 22 of
72 stages and never significantly worse (it's below it at 10 of them, by 0.0043 at most).

![Distance from the straight line](figures/paper_line_and_rrf.png)

*Left: nDCG@10 minus the straight line from old index to rebuild, all 12 pairs (thin) and their mean.
RRF is drawn at its best, and the dotted line is its mean with ties broken by document id. Right:
share of the top 10 that are migrated documents. An unbiased merge sits on the dashes, where that
share equals p.*

**RRF's ties.** RRF gives the *r*-th document of both lists the same score and doesn't say which one
goes first. In E1 to E7 the evaluation broke those ties by document id, which is arbitrary.
It makes a big difference, so `19_rrf_ties.py` tries every way:

| Who goes first | Stages below the old index | Worst stage | Worst stage on Quora |
| --- | --- | --- | --- |
| as in E1 to E7, by document id | 65 of 72 | −24% | −20% |
| the new index's document | 65 of 72 | −34% | −33% |
| the old index's document | 69 of 72 | −25% | −25% |
| the bigger side's (RRF at its best) | 64 of 72 | −20% | −11% |

RRF at its best is the fair comparison, and the one in the figures. (Picking the best of the rules
separately at every stage doesn't change the count: 64 of 72, and 70 of 78 with Quora.) It's significantly
below `dual_tail` at all 72 stages, by 0.045 on average, and significantly below the old index at 49. It's
above the old index at 8 stages, none of them before *p* = 0.4 and most on the two biggest upgrades.

Recall@100 can't depend on ties at all, because RRF's top 100 is always the first 50 of each list. There it's
below the old index at 49 of 72 stages too.

The calibrated strategies were designed on SciFact and FiQA. NFCorpus and the whole OpenAI
migration were held out, with predictions committed beforehand (see `NOTES.md` for what held and
what didn't).

### E2: the same on HNSW

The old index is built once and searched with a filter, the new one grows as documents arrive, and
the mixed one is rebuilt at every stage because its translation is refitted. M = 32,
efConstruction = 200, efSearch = 100, 200 and 400.

Filtered HNSW search is the weak spot. With 5% of the documents migrated, a filtered walk ends
before finding enough of them (up to 14% of results missing), which wrecks the calibration line:
`dual_tail` drops up to 0.047 below the old index. `dual_tail_hybrid` scans lists under 10% of the
corpus exactly, and then stays within 0.008 of exact search everywhere. The whole recipe on HNSW is under E7.

For RQ2, recall in the mixed index is split into native and translated documents. With 5% migrated
and efSearch = 100, HNSW finds 93.2% of the native documents that exact search returns and 98.1% of
the translated ones, averaged over the MiniLM pairs. The gap comes from bge-small, shrinks as more
documents are migrated, and a longer candidate list doesn't fully close it: on FiQA it's 80.6%
against 92.8% at efSearch = 100, and still 88.5% against 96.6% at 400.

### E3: re-embedding order

| Order | What goes next |
| --- | --- |
| random | any document |
| stratified | k-means on the old vectors; every prefix takes each cluster in proportion to its size |
| coverage | the documents least similar to anything already migrated (farthest-first) |

Orders are compared by the area under the nDCG@10-vs-*p* curve. For `dual_tail`, coverage-first is
never significantly better than random and once significantly worse. It does help the mixed index on
the small corpora (up to +0.06), where the adapter gets more varied training pairs.

### E4: where the calibration data comes from

![Calibration under three orders](figures/paper_order.png)

*Each dot is one dataset and model pair. Red line: `dual_tail`, calibrated on the migrated documents.*

`dual_tail` compares documents scored by both models. Is that needed? `dual_tail_unpaired` does
without, and `dual_refz` and `dual_tail_ref` embed a separate reference set with both models
instead. With a random order it hardly matters. Once documents are migrated topic by topic, the
migrated ones no longer look like the rest, and calibrating without shared documents is
significantly worse on all 12 pairs. A reference set does about as well as the migrated documents on
these datasets, but it has to be picked and embedded ahead of time. (On Quora its z-score version does
worse, see below.)

This is a missing-data problem: unmigrated documents have no new-model score. With a random order
they're missing completely at random. With any other order, whether a score is missing depends on
the old vectors, and it takes documents scored by both models to see how the two scales relate.

### E5: beating the straight line

Two things could do better than the line. The migrated documents have both an old and a new vector,
so `dual_fused` ranks them by both scores (70% new, 30% old; the weight was fixed on another
dataset, SQuAD). And documents that past queries used can go first, taking BEIR's train and dev
queries as the query log. An order made from the test queries themselves shows the ceiling.

Both work, in opposite situations. With every document re-embedded, 30% of the old model's score is
better than the full rebuild on 8 of 12 pairs (significantly on 6, by 0.009 to 0.017) and
significantly worse on FiQA to 3-large (−0.014). The popular-first order is significantly better than
random on the two pairs with the biggest upgrade gain, FiQA to MPNet and FiQA to 3-large. There,
95% of the rebuild's quality comes at *p* = 0.6 and 0.4 instead of 1.0 and 0.8.

### E7: the whole recipe

A fixed 30% is wrong for big upgrades, so E7 picks the weight on past queries with known answers
(BEIR's train and dev labels), using only the 20% of the documents migrated so far. With everything
re-embedded, the chosen weight does at least as well as the full rebuild on 11 of 13 pairs,
significantly better on 4, and never significantly worse (−0.003 at the lowest). On the two biggest
upgrades it picked 10%.

![The whole recipe on four migrations](figures/paper_recipe.png)

*nDCG@10 minus the old index. Teal: the recipe. Red: calibrated merging alone, with popular
documents first (dotted) and in random order (solid).*

The recipe:

1. Re-embed the documents past queries used first.
2. Until 20% is done, keep answering from the old index.
3. At 20%, choose the old model's weight on past queries with known answers.
4. From then on, merge both indexes by calibrated scores and score migrated documents with both models.

From 20% on it's above the old index at all 52 stages, significantly at 35, and by 0.019 in the median.
The old index was more than 5% behind the rebuild on 8 pairs. There, the recipe gets to 95% of the
rebuild's quality at *p* = 0.2 to 0.6, while RRF at its best only gets there when everything is
re-embedded. (95% of the quality isn't 95% of the gain. At that point the recipe has 36 to 94% of the
gain.) The recipe's area under the curve is higher than calibrated merging in random order on all 13
pairs, significantly on 8.

E7 uses exact search. `23_last_checks.py` runs the recipe on HNSW, set up like E2, for the 12 BEIR pairs:

| efSearch | Against exact search, worst stage | Above the old index (on HNSW too) | Results missing, at most |
| --- | --- | --- | --- |
| 100 | −0.0069 | 48 of 48 stages | 20% |
| 200 | −0.0016 | 48 of 48 stages | 13% |
| 400 | −0.0011 | 48 of 48 stages | 6% |

The missing results come from the order. E2 had none once small lists were scanned, as they are here, but its
order was random. With popular documents first, the filter depends on the queries, and a walk that stays close
to a query can run out of documents that pass it. nDCG@10 barely notices.

An upgrade doesn't help every query. Averaged over the 13 pairs, the full rebuild gives 32% of the queries a
better nDCG@10 than the old index and 19% a worse one. With the recipe it's 26% and 13% when 40% is
re-embedded, and 32% and 14% at the end.

Two things to know. Step 2 was added after seeing the results. E7 itself merged from the first
document on, and on Quora that was significantly below the old index at 5% and 10% (−0.008). Popular
documents are picked because the old model scores them high, so they're a skewed sample to calibrate
on, and more of them end up in the top 10 than either model would put there.

And taking the weight that does best on past queries is risky when few of them are labelled. With 50,
up to 42% of random draws pick a weight that costs more than 0.005 nDCG@10. Taking the smallest weight
within one standard error of the best one instead brings that down to 10%. With all the labels, that
rule does at least as well as the full rebuild on all 13 pairs. I added it after E7, so the curves
don't use it.

### Quora: 523,000 documents

MiniLM to bge-small again, with 2,000 of the test queries. The old index has 0.874 nDCG@10 and the
rebuild 0.886, so there's little to gain, and any damage from merging shows.

- The calibrated merge stays within 0.0072 of the straight line at every stage. Up to *p* = 0.4 it's a little
  below the old index, by 0.0044 at most (not significant). RRF at its best is 6 to 11% below the old index
  at every stage.
- Reference z-score fusion is up to 4.6% below the line. Weaviate reports 4.6% for it too, on the
  same dataset and models.
- With everything re-embedded, both models' scores beat the full rebuild (+0.0046, significant).
- Codes 16 times smaller cost at most 0.003.

### E6: a migration without twice the memory

Keeping every old vector until the end means two full sets of vectors. E6 swaps a document's old
vector for a small code (scalar or product quantization, 4 to 64 times smaller) as soon as the
document is migrated, so there's never more than one full vector per document. Codes score lower
than full vectors, so the calibration needs two steps: full precision to code, fitted on unmigrated
documents, then code to new model, fitted on migrated ones. After the migration the codes get a
second job: re-ranking the new index's top 100 with a bit of the old model's opinion.

On FiQA, codes 16 times smaller cost at most 0.0043 nDCG@10 (tested at *p* = 0.1, 0.4 and 0.8). With a
single calibration step, codes 32 times smaller lose 0.13 to 0.19 at *p* = 0.8.

### Cost

HNSW with efSearch = 100, one thread, halfway through the migration (*p* = 0.5). Medians in milliseconds,
without encoding the query. "Side by side" isn't measured directly: it's the slowest of the searches plus
the merging.

| | FiQA, MiniLM → bge | FiQA, ada-002 → 3-large | Quora, MiniLM → bge |
| --- | --- | --- | --- |
| One search in the finished index | 0.30 | 0.99 | 0.44 |
| `dual_tail`, one core | 1.07 | 2.41 | 1.38 |
| `dual_tail`, searches side by side | 0.45 | 1.03 | 0.54 |
| `dual_fused`, one core | 1.30 | 2.97 | 1.62 |
| `dual_fused`, searches side by side | 0.68 | 1.58 | 0.78 |
| After the migration, re-ranking with codes | 0.41 | 1.16 | 0.53 |

At the very start and end one of the lists covers under 10% of the documents and is scanned, which
on Quora takes 2 to 3.5 ms more. Encoding the query costs more than any of this: 8.5 ms with MiniLM,
17 ms with bge-small and 42.5 ms with MPNet, one query at a time on the CPU.

Bytes per document, vectors and links:

| | FiQA, MiniLM → bge | FiQA, ada-002 → 3-large | Quora, MiniLM → bge |
| --- | --- | --- | --- |
| Finished index alone | 1,808 | 12,560 | 1,808 |
| Both indexes at the end, old vectors kept | 3,616 | 18,976 | 3,616 |
| Both indexes at the end, old vectors as 16x codes | 2,183 | 13,244 | 2,177 |

### RQ2 follow-up: why native documents get lost

HNSW moves along links and keeps the efSearch best documents it has seen. When it stops, it has
checked the links of everything on that list, so a document it misses must be cut off: no path of
links leads to it from the rest of the query's exact top efSearch (Hua et al., 2025). The follow-up
applies that to a half-migrated index and counts how many native and translated documents are cut off.

99.7% of the 4,305 documents HNSW missed were cut off. On FiQA with bge-small, at *p* = 0.05 and
efSearch = 100, that's the case for 23% of the native documents in the top 10 and 10% of the
translated ones. Neither vector length nor the number of incoming links explains the difference.

## Data and models

| Dataset (BEIR) | Documents | Test queries | Used for |
| --- | --- | --- | --- |
| SciFact | 5,183 | 300 | everything |
| NFCorpus | 3,633 | 323 | everything |
| FiQA-2018 | 57,638 | 648 | everything |
| Quora | 522,931 | 10,000 (2,000 used) | scale test |

Exact search over each full collection, nDCG@10 × 100, with the published value in brackets:

| Key | Model | Dimensions | SciFact | NFCorpus | FiQA |
| --- | --- | --- | --- | --- | --- |
| `minilm` (old) | all-MiniLM-L6-v2 | 384 | 64.5 (64.5) | 31.6 (31.6) | 36.9 (36.9) |
| `mpnet` | all-mpnet-base-v2 | 768 | 65.6 (65.6) | 33.3 (33.3) | 50.0 (50.0) |
| `bge` | bge-small-en-v1.5 | 384 | 71.3 (71.3) | 34.3 (34.3) | 40.3 (40.3) |
| `ada002` (old) | text-embedding-ada-002 | 1536 | 72.9 (72.8) | 37.1 (37.0) | 44.4 (44.4) |
| `te3small` | text-embedding-3-small | 1536 | 73.2 (73.4) | 38.4 (38.3) | 44.9 (44.9) |
| `te3large` | text-embedding-3-large | 3072 | 77.7 (77.8) | 42.1 (42.1) | 55.1 (55.0) |

Published values are from the MTEB results and bge-small's model card (sources in `src/config.py`).
Documents are embedded as `title + " " + text`, vectors have length 1 and are compared by inner
product. bge-small gets its instruction (`Represent this sentence for searching relevant passages: `)
in front of queries only.

## Project structure

```
src/
  config.py          datasets, models, paths, published scores
  data.py            BEIR download and loading
  embed.py           encoding, chunked cache, vector checks
  openrouter.py      API embeddings: batching, retries, spending cap
  search.py          exact and HNSW search, ANN recall
  metrics.py         nDCG@10 and Recall@100 (pytrec_eval)
  stats.py           randomization test, bootstrap interval, Holm correction
  adapters.py        Procrustes, low-rank affine, residual MLP
  agnews.py, e0.py   E0
  migration.py       E1: stages and serving strategies
  hnsw_migration.py  E2: filtered and growing HNSW indexes
  orders.py          re-embedding orders (E3, E4, E5)
  calibration.py     E4: unpaired and reference-set calibration
  fusion.py          E5, E6: merging three searches, ranking with both models' scores
  compress.py        E6: small codes for the old vectors
scripts/             one per step, numbered in the order they run
tests/               checks on small made-up data, including one that corrupts the new vectors of
                     unmigrated documents and makes sure that no strategy notices
results/, figures/   what the scripts write
NOTES.md             lab notebook: setup, predictions, outcomes
```

`data/`, `cache/` and `.venv/` are not tracked.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `CUDA error: an illegal memory access` or `unspecified launch failure` | `scripts/gpu_stress_test.py` shows which part fails. Try `--attn eager`, and if that crashes too, `--device cpu`. The run resumes from saved chunks |
| `CUDA out of memory` | Lower `--batch-size` |
| `00_check_gpu.py` shows a `+cpu` build | `uv sync --reinstall-package torch` |
| bge-small scores far below the published values | The query instruction is missing. Check `query_prefix` in `src/config.py` and re-embed |
| `Cached ids ... don't match` | The dataset changed after embedding. Delete that folder under `cache/` and run again |

## References

The main ones. The report has the full list.

- Byun, Chang and Moon. PoTAS: Post-hoc tail alignment of similarity scores for embedding
  compatibility with mixed databases. arXiv:2611.39198, 2026.
- Cormack, Clarke and Buettcher. Reciprocal rank fusion outperforms Condorcet and individual rank
  learning methods. SIGIR, 2009.
- Douze et al. The Faiss library. IEEE Transactions on Big Data 12(2), 2026.
- Hua et al. Dynamically detect and fix hardness for efficient approximate nearest neighbor search.
  Proc. ACM Manag. Data 3(6), 2025.
- Malkov and Yashunin. Efficient and robust approximate nearest neighbor search using hierarchical
  navigable small world graphs. IEEE TPAMI, 2020.
- Smucker, Allan and Carterette. A comparison of statistical significance tests for information
  retrieval evaluation. CIKM, 2007.
- Thakur et al. BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval
  models. NeurIPS Datasets and Benchmarks, 2021.
- Trengrove. Migrating embedding models in-place. [Weaviate blog](https://weaviate.io/blog/migrating-embeddings-in-place),
  December 2026.
- Vejendla. Drift-Adapter: A practical approach to near zero-downtime embedding model upgrades in
  vector databases. EMNLP, 2025.
