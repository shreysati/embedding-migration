"""Tests on a tiny fake dataset with a fake model, so nothing gets downloaded.

    uv run pytest
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_beir, load_log_labels  # noqa: E402
from src.embed import get_embeddings  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.search import ann_recall, build_hnsw, exact_search, hnsw_search, to_run  # noqa: E402


class FakeModel:
    """Pretend SentenceTransformer. Each word gets its own slot in a 384-d bag-of-words vector."""

    max_seq_length = 256
    vocab = {}  # shared between instances so a word always lands in the same slot

    def __init__(self, dim=384):
        self.dim = dim
        self.calls = 0

    def encode(self, texts, normalize_embeddings=True, **kwargs):
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, self.vocab.setdefault(w, len(self.vocab)) % self.dim] += 1.0
        if normalize_embeddings:
            out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
        return out


def make_fake_beir(folder, name="scifact", n_docs=60):
    """Writes a small BEIR-style dataset. Query i shares two unique words with doc i."""
    d = Path(folder) / name
    (d / "qrels").mkdir(parents=True)
    with open(d / "corpus.jsonl", "w") as f:
        for i in range(n_docs):
            f.write(json.dumps({"_id": f"d{i}", "title": f"title{i}", "text": f"word{i} common filler"}) + "\n")
    with open(d / "queries.jsonl", "w") as f:
        for i in range(n_docs):
            f.write(json.dumps({"_id": f"q{i}", "text": f"title{i} word{i}"}) + "\n")
        f.write(json.dumps({"_id": "q_unlabelled", "text": "no labels for this one"}) + "\n")
    with open(d / "qrels" / "test.tsv", "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for i in range(0, n_docs, 2):          # only the even queries go in the test split
            f.write(f"q{i}\td{i}\t1\n")
    return Path(folder)


@pytest.fixture
def fake(tmp_path):
    data_dir = make_fake_beir(tmp_path / "data")
    return load_beir("scifact", data_dir=data_dir), tmp_path / "cache"


def test_load_keeps_only_labelled_queries_and_joins_title(fake):
    ds, _ = fake
    assert len(ds.doc_ids) == 60
    assert len(ds.query_ids) == 30 and "q_unlabelled" not in ds.query_ids
    assert ds.doc_texts[0] == "title0 word0 common filler"
    assert ds.qrels["q0"] == {"d0": 1}


def test_query_log_never_contains_test_queries(tmp_path):
    folder = make_fake_beir(tmp_path / "data")
    with open(folder / "scifact" / "queries.jsonl", "a") as f:
        f.write(json.dumps({"_id": "copycat", "text": "Title4  word4"}) + "\n")    # test query q4, retyped
    ds = load_beir("scifact", data_dir=folder)
    assert len(ds.log_ids) == 31 and not set(ds.log_ids) & set(ds.query_ids)       # 30 odd ones and q_unlabelled
    assert "copycat" not in ds.log_ids and ds.log_texts[ds.log_ids.index("q1")] == "title1 word1"
    vecs, ids = get_embeddings(ds, "minilm", "log", model=FakeModel(), cache_dir=tmp_path / "cache")
    assert vecs.shape == (31, 384) and ids == ds.log_ids


def test_log_labels_never_include_test_queries(tmp_path):
    folder = make_fake_beir(tmp_path / "data")
    head = "query-id\tcorpus-id\tscore\n"
    (folder / "scifact" / "qrels" / "train.tsv").write_text(head + "q1\td1\t1\nq2\td2\t1\nq3\td3\t0\n")
    (folder / "scifact" / "qrels" / "dev.tsv").write_text(head + "q5\td5\t2\n")
    ds = load_beir("scifact", data_dir=folder)
    # q2 is a test query and q3's only label says "not relevant"
    assert load_log_labels(ds, data_dir=folder) == {"q1": {"d1": 1}, "q5": {"d5": 2}}


def test_embeddings_are_cached_and_unit_length(fake):
    ds, cache = fake
    model = FakeModel()
    v1, ids1 = get_embeddings(ds, "minilm", "docs", model=model, cache_dir=cache)
    v2, ids2 = get_embeddings(ds, "minilm", "docs", model=model, cache_dir=cache)
    assert model.calls == 1                      # second time it read from disk
    assert np.allclose(v1, v2) and ids1 == ids2
    assert v1.shape == (60, 384) and v1.dtype == np.float32
    assert np.allclose(np.linalg.norm(v1, axis=1), 1, atol=1e-5)
    info = json.loads((cache / "scifact" / "minilm" / "info.json").read_text())
    assert info["docs_count"] == 60


def test_stale_cache_is_caught(fake):
    ds, cache = fake
    get_embeddings(ds, "minilm", "docs", model=FakeModel(), cache_dir=cache)
    ds.doc_ids = ds.doc_ids[::-1]                # as if the dataset changed after caching
    with pytest.raises(RuntimeError, match="don't match"):
        get_embeddings(ds, "minilm", "docs", model=FakeModel(), cache_dir=cache)


def test_query_prefix_only_goes_on_queries(fake):
    ds, cache = fake
    seen = []

    class Recorder(FakeModel):
        def encode(self, texts, **kw):
            seen.extend(texts)
            return super().encode(texts, **kw)

    get_embeddings(ds, "bge", "docs", model=Recorder(), cache_dir=cache)
    get_embeddings(ds, "bge", "queries", model=Recorder(), cache_dir=cache)
    prefix = "Represent this sentence for searching relevant passages: "
    assert not any(t.startswith(prefix) for t in seen[:60])
    assert all(t.startswith(prefix) for t in seen[60:])


def test_exact_search_finds_the_planted_answers(fake):
    ds, cache = fake
    model = FakeModel()
    docs, doc_ids = get_embeddings(ds, "minilm", "docs", model=model, cache_dir=cache)
    queries, query_ids = get_embeddings(ds, "minilm", "queries", model=model, cache_dir=cache)
    scores, idx = exact_search(docs, queries, k=10)
    res = evaluate(to_run(scores, idx, doc_ids, query_ids), ds.qrels, recall_k=10)
    assert res["ndcg@10"] == pytest.approx(1.0)
    assert res["recall@10"] == pytest.approx(1.0)
    assert len(res["per_query_ndcg"]) == 30


def test_padding_when_k_exceeds_corpus(fake):
    ds, cache = fake
    docs, doc_ids = get_embeddings(ds, "minilm", "docs", model=FakeModel(), cache_dir=cache)
    queries, query_ids = get_embeddings(ds, "minilm", "queries", model=FakeModel(), cache_dir=cache)
    scores, idx = exact_search(docs, queries, k=100)     # asking for more than the 60 docs we have
    run = to_run(scores, idx, doc_ids, query_ids)
    assert all(len(v) == 60 for v in run.values())


def test_hnsw_matches_exact_on_small_data():
    rng = np.random.default_rng(0)
    docs = rng.standard_normal((2000, 64)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = docs[:100] + 0.05 * rng.standard_normal((100, 64)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    _, exact_idx = exact_search(docs, queries, k=10)
    _, h_idx, ms = hnsw_search(build_hnsw(docs), queries, k=10, ef_search=256)
    assert ann_recall(h_idx, exact_idx, k=10) > 0.97
    assert ms > 0


def test_check_baselines_script_runs(tmp_path):
    """Runs 03_check_baselines.py on the fake data (pointed there with PROJECT_ROOT)."""
    make_fake_beir(tmp_path / "data")
    ds = load_beir("scifact", data_dir=tmp_path / "data")
    get_embeddings(ds, "minilm", "docs", model=FakeModel(), cache_dir=tmp_path / "cache")
    get_embeddings(ds, "minilm", "queries", model=FakeModel(), cache_dir=tmp_path / "cache")
    env = {**os.environ, "PROJECT_ROOT": str(tmp_path)}
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "03_check_baselines.py")],
                         env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "skip nfcorpus: not downloaded yet" in out.stdout
    assert (tmp_path / "results" / "baselines.csv").exists()
    assert (tmp_path / "results" / "hnsw_check.csv").exists()


def test_encoding_resumes_after_a_crash(fake, monkeypatch):
    """Crash partway, rerun, and make sure only the missing chunk gets encoded."""
    import src.embed as embed

    ds, cache = fake
    monkeypatch.setattr(embed, "CHUNK_SIZE", 25)          # 60 docs = chunks of 25, 25 and 10
    monkeypatch.setattr(embed._encode_in_chunks, "__defaults__", (25,))

    class Crashes(FakeModel):
        def encode(self, texts, **kw):
            if self.calls == 2:
                raise RuntimeError("pretend CUDA crash")
            return super().encode(texts, **kw)

    with pytest.raises(RuntimeError, match="pretend"):
        get_embeddings(ds, "minilm", "docs", model=Crashes(), cache_dir=cache)
    parts = cache / "scifact" / "minilm" / "docs_parts"
    assert sorted(p.name for p in parts.glob("0*.npy")) == ["00000.npy", "00001.npy"]

    second = FakeModel()
    vecs, ids = get_embeddings(ds, "minilm", "docs", model=second, cache_dir=cache)
    assert second.calls == 1                               # just the last chunk
    assert vecs.shape == (60, 384)
    assert not parts.exists()                              # chunks deleted once the full file is saved

    whole, _ = get_embeddings(ds, "minilm", "docs", model=FakeModel(), cache_dir=cache / "fresh")
    assert np.allclose(vecs, whole)                        # same as doing it in one go


def test_bad_vectors_are_rejected_and_not_saved(fake):
    """If the encoder returns NaNs (e.g. a bad GPU), nothing should get saved."""
    ds, cache = fake

    class Broken(FakeModel):
        def encode(self, texts, **kw):
            out = super().encode(texts, **kw)
            out[0, 0] = np.nan
            return out

    with pytest.raises(RuntimeError, match="NaN"):
        get_embeddings(ds, "minilm", "docs", model=Broken(), cache_dir=cache)
    assert not (cache / "scifact" / "minilm" / "docs.npy").exists()

    # and a file that got corrupted on disk should be caught when it's loaded
    get_embeddings(ds, "minilm", "docs", model=FakeModel(), cache_dir=cache)
    path = cache / "scifact" / "minilm" / "docs.npy"
    vecs = np.load(path)
    vecs[3] *= 2
    np.save(path, vecs)
    with pytest.raises(RuntimeError, match="unit length"):
        get_embeddings(ds, "minilm", "docs", model=FakeModel(), cache_dir=cache)
