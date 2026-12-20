"""nDCG and recall, computed with pytrec_eval (what BEIR uses)."""

import numpy as np
import pytrec_eval


def evaluate(run, qrels, ndcg_k=10, recall_k=100):
    """Mean nDCG@k and Recall@k on a 0-1 scale.

    Per-query scores are returned too, for confidence intervals later.
    """
    measures = {f"ndcg_cut.{ndcg_k}", f"recall.{recall_k}"}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, measures)
    per_query = evaluator.evaluate(run)

    ndcg = {q: v[f"ndcg_cut_{ndcg_k}"] for q, v in per_query.items()}
    recall = {q: v[f"recall_{recall_k}"] for q, v in per_query.items()}
    return {
        f"ndcg@{ndcg_k}": float(np.mean(list(ndcg.values()))),
        f"recall@{recall_k}": float(np.mean(list(recall.values()))),
        "per_query_ndcg": ndcg,
        "per_query_recall": recall,
    }
