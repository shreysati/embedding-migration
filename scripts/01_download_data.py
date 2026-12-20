"""Downloads SciFact, NFCorpus and FiQA, then checks they have the right number of docs and queries.

    uv run python scripts/01_download_data.py
"""

import _path  # noqa: F401
from src.config import DATASETS, EXPECTED_SIZES
from src.data import download_beir, load_beir


def main():
    all_good = True
    for name in DATASETS:
        download_beir(name)
        ds = load_beir(name)
        n_labels = sum(len(v) for v in ds.qrels.values())
        want = EXPECTED_SIZES[name]
        ok = len(ds.doc_ids) == want["docs"] and len(ds.query_ids) == want["test_queries"]
        all_good &= ok
        print(f"{name:9s} docs={len(ds.doc_ids):6d}  test queries={len(ds.query_ids):4d}  "
              f"relevance labels={n_labels:6d}  {'OK' if ok else 'MISMATCH, expected ' + str(want)}")
    print("\nAll sizes match." if all_good else "\nSome sizes don't match: re-download before going on.")


if __name__ == "__main__":
    main()
