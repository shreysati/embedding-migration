"""Tries to narrow down what's crashing on the GPU.

    uv run python scripts/gpu_stress_test.py

Runs five checks, each in a separate process (after a CUDA crash the GPU is
unusable for the rest of that process, so one failure would take down the rest):

    matmul          large matrix multiplies, compared against the CPU
    sdpa_math       attention, plain PyTorch version
    sdpa_efficient  attention, fused "memory-efficient" kernel (the default)
    model_sdpa      MiniLM on 5,000 texts, default attention
    model_eager     same, with eager attention

If just the sdpa ones fail, embed with --attn eager. If matmul fails too, it's
probably the driver or the card.
"""

import argparse
import subprocess
import sys
import time

CHECKS = ["matmul", "sdpa_math", "sdpa_efficient", "model_sdpa", "model_eager"]


def check_matmul():
    import torch
    torch.manual_seed(0)
    for _ in range(10):
        a = torch.randn(4096, 4096)
        b = torch.randn(4096, 4096)
        gpu = (a.cuda() @ b.cuda()).cpu()
        cpu = a @ b
        diff = (gpu - cpu).abs().max().item() / cpu.abs().max().item()
        assert diff < 1e-3, f"GPU and CPU results differ (relative {diff:.2e})"


def check_sdpa(backend_name):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend = {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION}[backend_name]
    torch.manual_seed(0)
    # MiniLM-sized: 12 heads x 32 dims, batch of 64, padded to the longest text
    for length in [32, 64, 128, 200, 256, 384, 512]:
        q, k, v = (torch.randn(64, 12, length, 32) for _ in range(3))
        real_lengths = torch.randint(1, length + 1, (64,))
        mask = torch.arange(length)[None, :] < real_lengths[:, None]   # True for real tokens, False for padding
        mask = mask[:, None, None, :]
        with sdpa_kernel(SDPBackend.MATH):
            expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        with sdpa_kernel(backend):
            got = F.scaled_dot_product_attention(q.cuda(), k.cuda(), v.cuda(), attn_mask=mask.cuda()).cpu()
        diff = (got - expected).abs().max().item()
        assert diff < 1e-3, f"length {length}: result differs from CPU by {diff:.2e}"


def check_model(attn):
    import random

    import numpy as np
    from sentence_transformers import SentenceTransformer

    random.seed(0)
    words = "vector index query document embedding model search graph retrieval cosine".split()
    # 5 to 400 words each, so some go past the 256-token limit like long abstracts do
    texts = [" ".join(random.choices(words, k=random.randint(5, 400))) for _ in range(5000)]
    kwargs = {"attn_implementation": attn}
    gpu_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda", model_kwargs=kwargs)
    gpu = gpu_model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    cpu_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu", model_kwargs=kwargs)
    cpu = cpu_model.encode(texts[:200], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    diff = np.abs(gpu[:200] - cpu).max()
    assert diff < 1e-3, f"GPU and CPU embeddings differ by {diff:.2e}"


def run_one(name):
    if name == "matmul":
        check_matmul()
    elif name == "sdpa_math":
        check_sdpa("math")
    elif name == "sdpa_efficient":
        check_sdpa("efficient")
    elif name == "model_sdpa":
        check_model("sdpa")
    elif name == "model_eager":
        check_model("eager")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", choices=CHECKS, help="run one check in this process (used internally)")
    args = p.parse_args()

    if args.run:
        run_one(args.run)
        return

    import torch
    if not torch.cuda.is_available():
        print("No CUDA GPU found, so there's nothing to test. Run scripts/00_check_gpu.py first.")
        return
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPU: {torch.cuda.get_device_name(0)}\n")

    for name in CHECKS:
        start = time.time()
        out = subprocess.run([sys.executable, __file__, "--run", name], capture_output=True, text=True, timeout=900)
        seconds = time.time() - start
        if out.returncode == 0:
            print(f"{name:15s} PASS  ({seconds:.0f}s)")
        else:
            lines = [ln for ln in out.stderr.strip().splitlines() if ln.strip()]
            reason = next((ln for ln in reversed(lines) if "Error" in ln or "error" in ln), lines[-1] if lines else "")
            print(f"{name:15s} FAIL  ({seconds:.0f}s)  {reason[:150]}")


if __name__ == "__main__":
    main()
