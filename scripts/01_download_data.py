"""Downloads SciFact, NFCorpus and FiQA, then checks they have the right number of docs and queries.

    uv run python scripts/01_download_data.py
    uv run python scripts/01_download_data.py --datasets quora     # 523k docs, for the scale test
"""

import argparse

import _path  # noqa: F401
from src.config import BIG_DATASETS, DATASETS, EXPECTED_SIZES
from src.data import download_beir, load_beir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS + BIG_DATASETS)
    args = p.parse_args()
    all_good = True
    for name in args.datasets:
        download_beir(name)
        ds = load_beir(name)
        n_labels = sum(len(v) for v in ds.qrels.values())
        want = EXPECTED_SIZES[name]
        ok = len(ds.doc_ids) == want["docs"] and len(ds.query_ids) == want["test_queries"]
        all_good &= ok
        print(f"{name:9s} docs={len(ds.doc_ids):6d}  test queries={len(ds.query_ids):4d}  "
              f"relevance labels={n_labels:6d}  other queries={len(ds.log_ids):5d}  "
              f"{'OK' if ok else 'MISMATCH, expected ' + str(want)}")
    print("\nAll sizes match." if all_good else "\nSome sizes don't match: re-download before going on.")


if __name__ == "__main__":
    main()
