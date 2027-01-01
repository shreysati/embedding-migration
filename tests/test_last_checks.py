"""Runs script 23 on toy data, and checks its two pieces against exact search and E1's code."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_e1 import skewed_toy, toy  # noqa: E402
from test_scripts import load_script, toy_beir  # noqa: E402

from src.fusion import search_lists  # noqa: E402
from src.hnsw_migration import GrowingIndex, build_hnsw  # noqa: E402
from src.migration import dual_tail, migrated_ids, to_run  # noqa: E402


@pytest.mark.parametrize("maker", [toy, skewed_toy], ids=["toy", "skewed"])
@pytest.mark.parametrize("p", [0.05, 0.4, 0.8])
def test_100_scores_is_dual_tail(maker, p):
    mod = load_script("23_last_checks")
    a, aq, b, bq, ids, qids, _ = maker()
    m = migrated_ids(np.random.default_rng(1).permutation(len(ids)), p)
    u = np.setdiff1d(np.arange(len(ids)), m)
    lists = search_lists(a, aq, b, bq, m, u, 400)
    assert to_run(*mod.tail_at_depth(lists, 100), ids, qids) == dual_tail(a, aq, b, bq, ids, qids, m, u)
    assert to_run(*mod.tail_at_depth(lists, 10), ids, qids) != dual_tail(a, aq, b, bq, ids, qids, m, u)


@pytest.mark.parametrize("p", [0.04, 0.5, 0.97, 1.0])
def test_a_wide_enough_walk_finds_what_exact_search_finds(p):
    mod = load_script("23_last_checks")
    a, aq, b, bq, ids, *_ = toy()
    n, order = len(ids), np.random.default_rng(3).permutation(len(ids))
    m = migrated_ids(order, p)
    u = np.setdiff1d(np.arange(n), m)
    grown = GrowingIndex(b.shape[1])
    grown.add(b, order[:len(m)])
    got = mod.hnsw_lists(build_hnsw(a), grown, a, aq, b, bq, m, u, ef=n)
    want = search_lists(a, aq, b, bq, m, u, 100)
    for g, w in zip((got.u_old, got.m_old, got.m_new), (want.u_old, want.m_old, want.m_new)):
        assert (g is None) == (w is None)
        if g is not None:
            k = w[1].shape[1]                                 # exact search stops when it runs out of docs
            np.testing.assert_array_equal(g[1][:, :k], w[1])
            np.testing.assert_allclose(g[0][:, :k], w[0], atol=1e-5)
            assert (g[1][:, k:] == -1).all()


def test_script_runs(tmp_path, monkeypatch, capsys):
    mod = load_script("23_last_checks")
    toy_beir(monkeypatch, mod, tmp_path)
    monkeypatch.setattr(mod, "results_dir", lambda old="minilm": tmp_path)
    monkeypatch.setattr(mod, "get_order", lambda _, name, old, a, s: np.random.default_rng(s).permutation(len(a)))
    pd.DataFrame([{"dataset": "toy", "new_model": "bge", "order": o, "weight": w}
                  for o, w in (("random", 0.9), ("demand", 0.2))]).to_csv(tmp_path / "e7_chosen.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["x", "--old-models", "minilm", "--datasets", "toy", "--new-models", "bge",
                                      "--seeds", "2"])
    mod.main()
    recipe, depth = pd.read_csv(tmp_path / "recipe_hnsw.csv"), pd.read_csv(tmp_path / "line_depth.csv")
    assert len(recipe) == len(mod.STAGES) * len(mod.EF) and (recipe.weight == 0.2).all()
    wide = recipe[recipe.ef_search == 400]                    # 400 of 600 docs: as good as exact search
    assert (wide.recipe_hnsw - wide.recipe_exact).abs().max() < 0.005 and (wide.missing < 0.001).all()
    assert len(depth) == 2 * len(mod.MID) * len(mod.DEPTHS) and depth["ndcg@10"].between(0, 1).all()
    out = capsys.readouterr().out
    assert "THE RECIPE ON HNSW" in out and "HOW MANY SCORES" in out

    # 21_paper_numbers.py works its numbers out again from the two files
    paper = load_script("21_paper_numbers")
    monkeypatch.setattr(paper, "results_dir", lambda old="minilm": tmp_path)
    paper.last_checks()
    again = capsys.readouterr().out
    worst = (recipe.recipe_hnsw - recipe.recipe_exact)[recipe.ef_search == 100].min()
    assert f"efSearch 100: {worst:+.4f} against exact search" in again and "of 4 stages" in again
    row = next(line.split() for line in out.splitlines() if line.split()[:1] == ["10"])
    assert f"line fitted on 10 scores instead of 100: {row[-2]} to {row[-1]} AUC" in again
