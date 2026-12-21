"""Tests for the OpenRouter encoder, with a fake HTTP session (no network, no money)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import openrouter  # noqa: E402
from src.openrouter import BudgetExceeded, OpenRouterModel  # noqa: E402


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, str(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    """Returns embeddings in shuffled order, and can fail the first few calls."""

    def __init__(self, dim=4, fail_first=0):
        self.dim, self.fail_first, self.calls = dim, fail_first, 0

    def post(self, url, json, **_):
        self.calls += 1
        if self.calls <= self.fail_first:
            return FakeResponse(429, {"error": "rate limited"})
        texts = json["input"]
        data = [{"index": i, "embedding": [len(t), 1.0] + [0.0] * (self.dim - 2)} for i, t in enumerate(texts)]
        data.reverse()
        return FakeResponse(200, {"data": data, "usage": {"prompt_tokens": 10 * len(texts)}})


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(openrouter.time, "sleep", lambda s: None)


def test_order_restored_and_normalized():
    budget = {"max": 1.0, "spent": 0.0}
    m = OpenRouterModel("x", price_per_m=0.02, budget=budget, session=FakeSession())
    vecs = m.encode(["a", "bbb", "cc"], batch_size=2)
    assert vecs.shape == (3, 4)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1)
    # first component was len(text) before normalizing, so the order is a, bbb, cc
    raw_ratio = vecs[:, 0] / vecs[:, 1]
    assert np.allclose(raw_ratio, [1, 3, 2])
    assert m.tokens_used == 30
    assert budget["spent"] == pytest.approx(30 * 0.02 / 1e6)


def test_retries_rate_limits():
    m = OpenRouterModel("x", 0.02, {"max": 1.0, "spent": 0.0}, session=FakeSession(fail_first=2))
    assert m.encode(["hello"]).shape == (1, 4)


def test_budget_stops_before_overspending():
    budget = {"max": 1e-9, "spent": 0.0}
    m = OpenRouterModel("x", 0.02, budget, session=FakeSession())
    with pytest.raises(BudgetExceeded):
        m.encode(["some text that costs money"])
    assert budget["spent"] == 0.0


def test_long_and_empty_texts():
    m = OpenRouterModel("x", 0.02, {"max": 1.0, "spent": 0.0}, session=FakeSession())
    vecs = m.encode(["", "y" * (openrouter.MAX_CHARS + 10)])
    assert vecs.shape == (2, 4) and m.truncated == 1


def test_missing_key_exits(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(SystemExit):
        openrouter.api_key()
