"""Adapters that map new-model vectors into the old model's space (Drift-Adapter, Vejendla 2025).

Three kinds, same as the paper:
    procrustes   closed-form rotation (orthogonal, or semi-orthogonal if the sizes differ)
    lowrank      U V^T x + t, rank 64 by default
    mlp          x + W2 gelu(W1 x), one hidden layer of 256, dropout 0.1

lowrank and mlp also learn a per-dimension scale on the output (the paper's "DSM").
All of them get trained to minimize ||g(new) - old||^2 on paired embeddings.

Two things the paper doesn't spell out, so these are our calls:
- MiniLM is 384-d and MPNet is 768-d. Procrustes handles that as is (the SVD gives
  a 384x768 map). For the MLP the skip connection can't be plain x, so we use a
  learned linear layer for it when the sizes differ.
- Outputs get normalized again before searching, since the index uses inner product.
"""

import copy
import time

import numpy as np
import torch
from torch import nn


def normalize(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


# ---------- Procrustes ----------

class ProcrustesAdapter:
    """g(x) = R x with R orthogonal (or with orthonormal rows when d_out < d_in)."""

    name = "procrustes"

    def fit(self, new, old, scale=False):
        # R = U V^T from the SVD of old^T new, same as the paper's formula
        u, _, vt = np.linalg.svd(old.T @ new, full_matrices=False)
        self.R = (u @ vt).astype(np.float32)          # (d_old, d_new)
        self.s = np.ones(old.shape[1], dtype=np.float32)
        if scale:
            # optional DSM, fit after the fact: per-dimension least squares
            mapped = new @ self.R.T
            self.s = ((mapped * old).sum(0) / ((mapped ** 2).sum(0) + 1e-12)).astype(np.float32)
        return self

    def transform(self, x):
        return normalize((x @ self.R.T) * self.s).astype(np.float32)


# ---------- the two trained ones ----------

class LowRankAffine(nn.Module):
    """g(x) = U V^T x + t, then a learned scale per output dimension."""

    def __init__(self, d_in, d_out, rank=64):
        super().__init__()
        self.V = nn.Linear(d_in, rank, bias=False)
        self.U = nn.Linear(rank, d_out, bias=True)  # the bias is t
        self.scale = nn.Parameter(torch.ones(d_out))

    def forward(self, x):
        return self.U(self.V(x)) * self.scale


class ResidualMLP(nn.Module):
    """g(x) = skip(x) + W2 gelu(W1 x), then a learned scale per output dimension.

    skip is just x when the sizes match, otherwise a linear layer (see top of file).
    """

    def __init__(self, d_in, d_out, hidden=256, dropout=0.1):
        super().__init__()
        self.skip = nn.Identity() if d_in == d_out else nn.Linear(d_in, d_out, bias=False)
        self.body = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_out),
        )
        self.scale = nn.Parameter(torch.ones(d_out))

    def forward(self, x):
        return (self.skip(x) + self.body(x)) * self.scale


class TrainedAdapter:
    """Wraps LowRankAffine or ResidualMLP with the paper's training setup.

    AdamW (lr 3e-4, weight decay 0.01), batch 256, up to 50 epochs, MSE loss,
    80/20 train/val split, stop after 5 epochs without val improvement.
    """

    def __init__(self, kind, rank=64, hidden=256, device="cpu"):
        self.name = kind
        self.kind, self.rank, self.hidden, self.device = kind, rank, hidden, device

    def fit(self, new, old, seed=0, epochs=50, patience=5, batch_size=256, lr=3e-4, weight_decay=0.01):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        d_in, d_out = new.shape[1], old.shape[1]
        if self.kind == "lowrank":
            model = LowRankAffine(d_in, d_out, self.rank)
        elif self.kind == "mlp":
            model = ResidualMLP(d_in, d_out, self.hidden)
        else:
            raise ValueError(f"unknown adapter kind {self.kind}")
        model.to(self.device)

        order = rng.permutation(len(new))
        n_train = int(0.8 * len(new))
        tr, va = order[:n_train], order[n_train:]
        x_tr = torch.tensor(new[tr], device=self.device)
        y_tr = torch.tensor(old[tr], device=self.device)
        x_va = torch.tensor(new[va], device=self.device)
        y_va = torch.tensor(old[va], device=self.device)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.MSELoss()
        best, best_state, bad_epochs = float("inf"), None, 0
        self.history = []

        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(len(x_tr), device=self.device)
            for i in range(0, len(perm), batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad()
                loss = loss_fn(model(x_tr[idx]), y_tr[idx])
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                val = loss_fn(model(x_va), y_va).item()
            self.history.append(val)
            if val < best - 1e-7:
                best, best_state, bad_epochs = val, copy.deepcopy(model.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        self.model = model
        self.best_val_loss = best
        self.epochs_run = len(self.history)
        return self

    def transform(self, x):
        with torch.no_grad():
            out = self.model(torch.tensor(x, device=self.device)).cpu().numpy()
        return normalize(out).astype(np.float32)


def make_adapter(kind, device="cpu"):
    if kind == "procrustes":
        return ProcrustesAdapter()
    return TrainedAdapter(kind, device=device)


def per_query_latency_us(adapter, queries, n=1000):
    """Average time to map one query on its own, in microseconds (how the paper reports it)."""
    sample = queries[:n]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # one query at a time, like a server handling a single request
    try:
        start = time.perf_counter()
        for q in sample:
            adapter.transform(q[None, :])
        return 1e6 * (time.perf_counter() - start) / len(sample)
    finally:
        torch.set_num_threads(threads)
