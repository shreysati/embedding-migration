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

# sizes of the test splits, used to spot a broken download
EXPECTED_SIZES = {
    "scifact": {"docs": 5183, "test_queries": 300},
    "nfcorpus": {"docs": 3633, "test_queries": 323},
    "fiqa": {"docs": 57638, "test_queries": 648},
}

# minilm is the old model (A), mpnet and bge are the two upgrades (B1, B2).
# bge needs this instruction in front of queries only. The other two take plain text.
MODELS = {
    "minilm": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": 384,
        "query_prefix": "",
    },
    "mpnet": {
        "name": "sentence-transformers/all-mpnet-base-v2",
        "dim": 768,
        "query_prefix": "",
    },
    "bge": {
        "name": "BAAI/bge-small-en-v1.5",
        "dim": 384,
        "query_prefix": "Represent this sentence for searching relevant passages: ",
    },
}

# Published nDCG@10 (x100) with every doc in the index. We count anything within 1.5 as a match.
# minilm and mpnet come from the MTEB results repo (github.com/embeddings-benchmark/results,
# results/sentence-transformers__<model>/<revision>/<Task>.json, mteb 1.12.75).
# bge comes from the MTEB numbers on its model card.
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
}
