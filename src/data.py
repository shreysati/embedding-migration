"""Downloading and reading BEIR datasets.

Each dataset unzips into a folder with corpus.jsonl (the documents), queries.jsonl,
and qrels/test.tsv (which docs are relevant to which query).
"""

import csv
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import requests
from tqdm import tqdm

from .config import BEIR_URL, DATA_DIR


@dataclass
class Dataset:
    name: str
    doc_ids: list
    doc_texts: list      # same order as doc_ids
    query_ids: list      # only test queries that have labels
    query_texts: list
    qrels: dict          # {query_id: {doc_id: relevance}}
    log_ids: list = field(default_factory=list)      # the other queries (train and dev), used as a
    log_texts: list = field(default_factory=list)    # stand-in query log. Their labels are never read


def download_beir(name, data_dir=DATA_DIR):
    """Download and unzip a BEIR dataset. Skips it if it's already there."""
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
    """Load one downloaded dataset into memory."""
    folder = Path(data_dir) / name

    doc_ids, doc_texts = [], []
    with open(folder / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(str(d["_id"]))
            # title + body, same as BEIR does it
            doc_texts.append(f"{d.get('title', '')} {d.get('text', '')}".strip())

    qrels = {}
    with open(folder / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # skip header
        for qid, did, score in reader:
            qrels.setdefault(str(qid), {})[str(did)] = int(score)

    all_queries = {}
    with open(folder / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            all_queries[str(q["_id"])] = q["text"]

    # queries.jsonl has every split's queries, we only want the labelled test ones
    query_ids = sorted(qid for qid in qrels if qid in all_queries)
    query_texts = [all_queries[qid] for qid in query_ids]

    # everything else is our query log, minus any query worded exactly like a test query
    test_texts = {" ".join(t.lower().split()) for t in query_texts}
    log_ids = sorted(qid for qid, t in all_queries.items()
                     if qid not in qrels and " ".join(t.lower().split()) not in test_texts)
    log_texts = [all_queries[qid] for qid in log_ids]

    return Dataset(name, doc_ids, doc_texts, query_ids, query_texts, qrels, log_ids, log_texts)


def load_log_labels(ds, data_dir=DATA_DIR):
    """Labels of the logged queries (train and dev), for choosing a weight in E7. Test labels aren't in here."""
    known, qrels = set(ds.log_ids), {}
    for split in ("train", "dev"):
        path = Path(data_dir) / ds.name / "qrels" / f"{split}.tsv"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader)
            for qid, did, score in reader:
                if str(qid) in known and int(score) > 0:
                    qrels.setdefault(str(qid), {})[str(did)] = int(score)
    return qrels
