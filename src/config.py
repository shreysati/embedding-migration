"""Settings shared by everything: datasets, models, folders, and the scores we should match."""

import os
from pathlib import Path

# set PROJECT_ROOT to keep data somewhere else (tests use this too)
ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"      # embeddings
RESULTS_DIR = ROOT / "results"

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"

DATASETS = ["scifact", "nfcorpus", "fiqa"]

# the scale test. Not in DATASETS, so scripts only touch it when asked with --datasets quora
BIG_DATASETS = ["quora"]

# sizes of the test splits, used to spot a broken download
EXPECTED_SIZES = {
    "scifact": {"docs": 5183, "test_queries": 300},
    "nfcorpus": {"docs": 3633, "test_queries": 323},
    "fiqa": {"docs": 57638, "test_queries": 648},
    "quora": {"docs": 522931, "test_queries": 10000},
}

# Two migrations. Local models: minilm is the old model (A), mpnet and bge are the two
# upgrades. API models through OpenRouter: ada002 is the old model, te3small and te3large
# the upgrades (the real switch OpenAI users made in 2024).
# bge needs this instruction in front of queries only. The others take plain text.
MODELS = {
    "minilm": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "label": "MiniLM",
        "dim": 384,
        "query_prefix": "",
    },
    "mpnet": {
        "name": "sentence-transformers/all-mpnet-base-v2",
        "label": "MPNet",
        "dim": 768,
        "query_prefix": "",
    },
    "bge": {
        "name": "BAAI/bge-small-en-v1.5",
        "label": "bge-small",
        "dim": 384,
        "query_prefix": "Represent this sentence for searching relevant passages: ",
    },
    "ada002": {
        "name": "openai/text-embedding-ada-002",
        "label": "ada-002",
        "dim": 1536,
        "query_prefix": "",
        "api": True,
    },
    "te3small": {
        "name": "openai/text-embedding-3-small",
        "label": "3-small",
        "dim": 1536,
        "query_prefix": "",
        "api": True,
    },
    "te3large": {
        "name": "openai/text-embedding-3-large",
        "label": "3-large",
        "dim": 3072,
        "query_prefix": "",
        "api": True,
    },
}

LOCAL_MODELS = [k for k, v in MODELS.items() if not v.get("api")]
API_MODELS = [k for k, v in MODELS.items() if v.get("api")]

# which new models go with which old model
MIGRATIONS = {"minilm": ["mpnet", "bge"], "ada002": ["te3small", "te3large"]}


def results_dir(old="minilm"):
    """Where an experiment's CSVs go. The MiniLM migration keeps the original results/ folder."""
    return RESULTS_DIR if old == "minilm" else RESULTS_DIR / f"from_{old}"


def figures_dir(old="minilm"):
    return ROOT / "figures" if old == "minilm" else ROOT / "figures" / f"from_{old}"

# Published nDCG@10 (x100) with every doc in the index. We count anything within 1.5 as a match.
# minilm and mpnet come from the MTEB results repo (github.com/embeddings-benchmark/results,
# results/sentence-transformers__<model>/<revision>/<Task>.json, mteb 1.12.75).
# bge comes from the MTEB numbers on its model card.
# The OpenAI ones come from the MTEB leaderboard's EXTERNAL_MODEL_RESULTS.json (ndcg_at_10).
PUBLISHED_NDCG10 = {
    ("minilm", "scifact"): 64.51,
    ("minilm", "nfcorpus"): 31.59,
    ("minilm", "fiqa"): 36.87,
    ("mpnet", "scifact"): 65.57,
    ("mpnet", "nfcorpus"): 33.29,
    ("mpnet", "fiqa"): 49.96,
    ("bge", "scifact"): 71.3,
    ("bge", "nfcorpus"): 34.3,
    ("bge", "fiqa"): 40.3,
    ("ada002", "scifact"): 72.75,
    ("ada002", "nfcorpus"): 36.97,
    ("ada002", "fiqa"): 44.41,
    ("te3small", "scifact"): 73.37,
    ("te3small", "nfcorpus"): 38.33,
    ("te3small", "fiqa"): 44.91,
    ("te3large", "scifact"): 77.77,
    ("te3large", "nfcorpus"): 42.07,
    ("te3large", "fiqa"): 55.0,
}
