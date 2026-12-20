"""Step 0: check that PyTorch can see the GPU.

Run:  uv run python scripts/00_check_gpu.py
"""

import torch

print(f"PyTorch {torch.__version__}")
if torch.cuda.is_available():
    print(f"CUDA available: yes ({torch.version.cuda})")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    free, total = torch.cuda.mem_get_info()
    print(f"GPU memory: {free / 1e9:.1f} GB free of {total / 1e9:.1f} GB")
elif torch.backends.mps.is_available():
    print("Apple GPU (MPS) available")
else:
    print("No GPU found, so embedding will run on the CPU (slower but works).")
    if "+cpu" in torch.__version__ or "cu" not in torch.__version__:
        print("This looks like a CPU-only PyTorch build. See README troubleshooting.")
