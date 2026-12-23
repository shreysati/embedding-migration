"""Embed the three datasets with the OpenAI models through OpenRouter.

    set OPENROUTER_API_KEY=sk-or-...
    uv run python scripts/09_embed_api.py                 # dry run: prices and cost estimate only
    uv run python scripts/09_embed_api.py --go            # embed, stopping at --max-dollars
    uv run python scripts/09_embed_api.py --models ada002 --kinds log --go   # train/dev queries, for E5

The dry run asks OpenRouter which of the models it has and what they cost, estimates the
tokens (characters / 4) and prints the bill before anything is sent. With --go, spending is
counted from the token numbers the API returns, and the run stops before any request
that would go over --max-dollars.

Vectors are cached like the local models' (cache/<dataset>/<model>/), saved every 5,000
texts, so a run that stops halfway picks up where it left off without paying twice.
At the end it prints each model's nDCG@10 with every doc in the index, as a sanity check.
"""

import argparse

import _path  # noqa: F401
from src.config import API_MODELS, DATASETS, MODELS
from src.data import load_beir
from src.embed import get_embeddings, is_cached
from src.metrics import evaluate
from src.migration import search, to_run
from src.openrouter import BudgetExceeded, OpenRouterModel, estimate_tokens, list_models


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=API_MODELS, choices=API_MODELS)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--kinds", nargs="+", default=["docs", "queries"], choices=["docs", "queries", "log"])
    p.add_argument("--max-dollars", type=float, default=6.0)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--go", action="store_true", help="actually call the API (default is a dry run)")
    args = p.parse_args()

    prices = list_models()
    datasets = {name: load_beir(name) for name in args.datasets}

    print(f"{'model':10} {'OpenRouter id':32} {'$/M tokens':>10} {'est. tokens':>12} {'est. cost':>10}")
    total, plan = 0.0, []
    for key in args.models:
        model_id = MODELS[key]["name"]
        if model_id not in prices:
            print(f"{key:10} {model_id:32} {'not on OpenRouter':>34}")
            continue
        tokens = 0
        for ds in datasets.values():
            texts = {"docs": ds.doc_texts, "queries": ds.query_texts, "log": ds.log_texts}
            tokens += sum(estimate_tokens(texts[kind]) for kind in args.kinds if not is_cached(ds.name, key, kind))
        cost = tokens * prices[model_id] / 1e6
        total += cost
        plan.append(key)
        print(f"{key:10} {model_id:32} {prices[model_id]:10.3f} {tokens / 1e6:11.2f}M {cost:9.2f}$")
    print(f"estimated total ${total:.2f} (budget ${args.max_dollars:.2f}); already-cached files are skipped")

    if not args.go:
        print("\nDry run. Add --go to embed.")
        return
    if total > args.max_dollars:
        raise SystemExit("The estimate is over budget. Raise --max-dollars or embed fewer models/datasets.")

    budget = {"max": args.max_dollars, "spent": 0.0}
    try:
        for key in plan:
            model = OpenRouterModel(MODELS[key]["name"], prices[MODELS[key]["name"]], budget)
            for ds in datasets.values():
                for kind in args.kinds:
                    if is_cached(ds.name, key, kind):
                        continue
                    print(f"\n{key} {ds.name} {kind}")
                    get_embeddings(ds, key, kind, model=model, batch_size=args.batch_size)
                    print(f"  spent so far ${budget['spent']:.3f}")
            if model.truncated:
                print(f"  {key}: {model.truncated} texts were cut to fit the token limit")
    except BudgetExceeded as e:
        print(f"\n{e}\nEverything saved so far stays cached; rerun with a bigger budget to finish.")
        return
    print(f"\nDone. Spent about ${budget['spent']:.3f}.")

    # sanity check: full-index nDCG@10 for each model
    print("\nnDCG@10 with every doc in the index (exact search):")
    for key in args.models:
        for ds in datasets.values():
            if is_cached(ds.name, key, "docs") and is_cached(ds.name, key, "queries"):
                d, _ = get_embeddings(ds, key, "docs")
                q, _ = get_embeddings(ds, key, "queries")
                s, i = search(d, q, 100)
                score = evaluate(to_run(s, i, ds.doc_ids, ds.query_ids), ds.qrels)["ndcg@10"]
                print(f"  {key:10} {ds.name:10} {score:.3f}")


if __name__ == "__main__":
    main()
