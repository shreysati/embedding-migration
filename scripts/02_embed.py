"""Step 2: embed documents and test queries with each model, and save them.

Run everything:            python scripts/02_embed.py
Start small to test:       python scripts/02_embed.py --datasets scifact --models minilm
Bigger batches on a GPU:   python scripts/02_embed.py --batch-size 256

Already-saved embeddings are skipped, so it's safe to stop and re-run.
"""

import argparse
import time

import _path  # noqa: F401
from src.config import DATASETS, MODELS
from src.data import load_beir
from src.embed import get_embeddings, load_model, pick_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    print(f"Device: {pick_device()}")
    for model_key in args.models:
        model = load_model(model_key)  # load once per model, reuse for every dataset
        for name in args.datasets:
            ds = load_beir(name)
            for kind in ("docs", "queries"):
                start = time.time()
                vecs, _ = get_embeddings(ds, model_key, kind, model=model, batch_size=args.batch_size)
                print(f"{model_key:7s} {name:9s} {kind:8s} {vecs.shape}  {time.time() - start:6.1f}s")


if __name__ == "__main__":
    main()
