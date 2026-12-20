"""Download and load BEIR datasets.

A BEIR dataset is a folder with three parts:
  corpus.jsonl   one document per line: {"_id", "title", "text"}
  queries.jsonl  one query per line: {"_id", "text"}
  qrels/test.tsv which documents are relevant to which query (query-id, corpus-id, score)
"""

import csv
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

from .config import BEIR_URL, DATA_DIR


@dataclass
class Dataset:
    name: str
    doc_ids: list        # document ids, in a fixed order
    doc_texts: list      # "title text" for each document, same order
    query_ids: list      # test queries that have at least one relevance label
    query_texts: list
    qrels: dict          # {query_id: {doc_id: relevance}}


def download_beir(name, data_dir=DATA_DIR):
    """Download and unzip one BEIR dataset. Does nothing if it is already there."""
    data_dir = Path(data_dir)
    target = data_dir / name
    if (target / "corpus.jsonl").exists():
        return target

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / f"{name}.zip"
    url = BEIR_URL.format(name=name)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(zip_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))

    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    zip_path.unlink()
    return target


def load_beir(name, split="test", data_dir=DATA_DIR):
    """Read a downloaded BEIR dataset into memory."""
    folder = Path(data_dir) / name

    doc_ids, doc_texts = [], []
    with open(folder / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(str(d["_id"]))
            # BEIR's own convention: title and body joined with a space.
            doc_texts.append(f"{d.get('title', '')} {d.get('text', '')}".strip())

    qrels = {}
    with open(folder / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header row
        for qid, did, score in reader:
            qrels.setdefault(str(qid), {})[str(did)] = int(score)

    all_queries = {}
    with open(folder / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            all_queries[str(q["_id"])] = q["text"]

    # Keep only queries that are in this split's labels, in a stable order.
    query_ids = sorted(qid for qid in qrels if qid in all_queries)
    query_texts = [all_queries[qid] for qid in query_ids]

    return Dataset(name, doc_ids, doc_texts, query_ids, query_texts, qrels)
