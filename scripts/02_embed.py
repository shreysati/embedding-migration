"""Embeds the docs and test queries of each dataset with each local model and caches them.

    uv run python scripts/02_embed.py                                   # everything
    uv run python scripts/02_embed.py --kinds log --models minilm       # train/dev queries, for E5's demand order
    uv run python scripts/02_embed.py --datasets scifact --models minilm   # quick test
    uv run python scripts/02_embed.py --attn eager      # if the GPU crashes
    uv run python scripts/02_embed.py --device cpu      # skip the GPU entirely

Anything already cached is skipped, and a half-done run picks up where it stopped.
"""

import argparse
import time

import _path  # noqa: F401
from src.config import DATASETS, LOCAL_MODELS
from src.data import load_beir
from src.embed import get_embeddings, load_model, pick_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--models", nargs="+", default=LOCAL_MODELS, choices=LOCAL_MODELS,
                   help="local models only; the OpenAI ones go through 09_embed_api.py")
    p.add_argument("--kinds", nargs="+", default=["docs", "queries"], choices=["docs", "queries", "log"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--attn", choices=["sdpa", "eager"], default=None,
                   help="eager = don't use PyTorch's fused attention kernels")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = p.parse_args()

    device = pick_device() if args.device == "auto" else args.device
    print(f"Device: {device}   Attention: {args.attn or 'sdpa (default)'}")
    for model_key in args.models:
        model = load_model(model_key, device=device, attn=args.attn)  # once per model, not per dataset
        for name in args.datasets:
            ds = load_beir(name)
            for kind in args.kinds:
                start = time.time()
                vecs, _ = get_embeddings(ds, model_key, kind, model=model, batch_size=args.batch_size)
                print(f"{model_key:7s} {name:9s} {kind:8s} {vecs.shape}  {time.time() - start:6.1f}s")


if __name__ == "__main__":
    main()
