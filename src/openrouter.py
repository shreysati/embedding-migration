"""Embedding through OpenRouter's API, for the OpenAI models.

OpenRouterModel has the same encode() as a sentence-transformers model, so the caching
and resume code in embed.py works unchanged: if a run dies halfway, the chunks already
saved are not paid for again.

It counts the tokens the API reports and stops before a request would go past the budget.
The key comes from the OPENROUTER_API_KEY environment variable and is never written down.
"""

import os
import time

import numpy as np
import requests

API = "https://openrouter.ai/api/v1"
MAX_CHARS = 24000      # roughly 6k tokens, under the models' 8,191-token limit
CHARS_PER_TOKEN = 4    # OpenAI's rule of thumb for English, used only for estimates


class BudgetExceeded(RuntimeError):
    pass


def api_key():
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY first (in CMD: set OPENROUTER_API_KEY=sk-or-...)")
    return key


def list_models(session=requests):
    """{model id: price in dollars per million input tokens} for every embedding model."""
    r = session.get(f"{API}/embeddings/models", headers={"Authorization": f"Bearer {api_key()}"}, timeout=30)
    r.raise_for_status()
    return {m["id"]: float(m["pricing"]["prompt"]) * 1e6 for m in r.json()["data"]}


def estimate_tokens(texts):
    return sum(min(len(t), MAX_CHARS) for t in texts) / CHARS_PER_TOKEN


class OpenRouterModel:
    """Calls the embeddings endpoint in batches, with retries and a spending cap.

    spent_dollars is shared by passing the same `budget` dict to several models.
    """

    def __init__(self, name, price_per_m, budget, session=requests, retries=6):
        self.name = name
        self.price_per_m = price_per_m
        self.budget = budget            # {"max": dollars, "spent": dollars}
        self.session = session
        self.retries = retries
        self.tokens_used = 0
        self.truncated = 0
        self.max_seq_length = None      # embed.py records this; not meaningful here
        self.attn_used = None

    def _post(self, batch):
        for attempt in range(self.retries):
            try:
                r = self.session.post(f"{API}/embeddings", timeout=120,
                                      headers={"Authorization": f"Bearer {api_key()}"},
                                      json={"model": self.name, "input": batch})
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                return r.json()
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
                if attempt == self.retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"    request failed ({e}); retrying in {wait}s")
                time.sleep(wait)

    def encode(self, texts, batch_size=128, normalize_embeddings=True, **_):
        out = []
        for lo in range(0, len(texts), batch_size):
            batch = []
            for t in texts[lo:lo + batch_size]:
                if len(t) > MAX_CHARS:
                    self.truncated += 1
                    t = t[:MAX_CHARS]
                batch.append(t if t.strip() else " ")   # the API rejects empty strings
            cost_guess = estimate_tokens(batch) * self.price_per_m / 1e6
            if self.budget["spent"] + cost_guess > self.budget["max"]:
                raise BudgetExceeded(f"Stopping: next request would pass the ${self.budget['max']:.2f} budget "
                                     f"(spent ${self.budget['spent']:.3f} so far). Raise --max-dollars to go on.")
            body = self._post(batch)
            rows = sorted(body["data"], key=lambda d: d["index"])   # don't trust the order
            if len(rows) != len(batch):
                raise RuntimeError(f"Asked for {len(batch)} embeddings, got {len(rows)}")
            used = body.get("usage", {}).get("prompt_tokens") or estimate_tokens(batch)
            self.tokens_used += used
            self.budget["spent"] += used * self.price_per_m / 1e6
            out.append(np.asarray([d["embedding"] for d in rows], dtype=np.float32))
        vecs = np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)
        if normalize_embeddings and len(vecs):
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs
