"""Project settings: datasets, models, folders and the scores we expect to match."""

import os
from pathlib import Path

# Everything lives under the project folder unless PROJECT_ROOT says otherwise.
# On Colab, point PROJECT_ROOT at a Google Drive folder so downloads and
# embeddings survive when the runtime resets.
ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = ROOT / "data"        # raw BEIR files
CACHE_DIR = ROOT / "cache"      # saved embeddings
RESULTS_DIR = ROOT / "results"  # csv files with numbers for the report

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"

DATASETS = ["scifact", "nfcorpus", "fiqa"]

# What each test split should contain, so we notice a bad download.
EXPECTED_SIZES = {
    "scifact": {"docs": 5183, "test_queries": 300},
    "nfcorpus": {"docs": 3633, "test_queries": 323},
    "fiqa": {"docs": 57638, "test_queries": 648},
}

# A = old model, B1 and B2 = the two upgrades in the proposal.
# bge wants an instruction in front of each query (not documents);
# the two sentence-transformers models want nothing.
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

# Published nDCG@10 (x100) for a full rebuild. Our numbers should land
# within about 1.5 points. Sources:
#   bge: model card MTEB results.
#   mpnet scifact/fiqa: MTEB numbers quoted in the fin-mpnet-base model card.
#   minilm scifact/nfcorpus: arXiv 2609.15576, Table A.1.
#   None = not checked against a source yet; fill in from the MTEB leaderboard.
PUBLISHED_NDCG10 = {
    ("minilm", "scifact"): 64.5,
    ("minilm", "nfcorpus"): 31.7,
    ("minilm", "fiqa"): None,
    ("mpnet", "scifact"): 65.6,
    ("mpnet", "nfcorpus"): None,
    ("mpnet", "fiqa"): 50.0,
    ("bge", "scifact"): 71.3,
    ("bge", "nfcorpus"): 34.3,
    ("bge", "fiqa"): 40.3,
}
