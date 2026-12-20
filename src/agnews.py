"""AG News, for reproducing Drift-Adapter.

The paper's database is articles from the training split and its queries are
articles from the test split, kept apart. AG News only has 120,000 train and
7,600 test articles, so we use all of them unless told to take a sample.
"""

import numpy as np

from .data import Dataset

HF_NAME = "fancyzhx/ag_news"


def load_agnews(n_db=None, n_queries=None, seed=0):
    """Returns a Dataset: train articles as the docs, test articles as the queries.

    n_db / n_queries take a random sample (handy for a quick first run).
    Sampled versions get their own name, so their cache doesn't mix with the full one.
    """
    from datasets import load_dataset

    ds = load_dataset(HF_NAME)
    train = ds["train"]["text"]
    test = ds["test"]["text"]

    rng = np.random.default_rng(seed)
    db_idx = np.arange(len(train)) if n_db is None else np.sort(rng.choice(len(train), n_db, replace=False))
    q_idx = np.arange(len(test)) if n_queries is None else np.sort(rng.choice(len(test), n_queries, replace=False))

    name = "agnews" if n_db is None and n_queries is None else f"agnews_{len(db_idx)}_{len(q_idx)}"
    return Dataset(
        name=name,
        doc_ids=[f"train-{i}" for i in db_idx],
        doc_texts=[train[i] for i in db_idx],
        query_ids=[f"test-{i}" for i in q_idx],
        query_texts=[test[i] for i in q_idx],
        qrels={},  # no relevance labels here, the ground truth is the new model's own neighbours
    )
