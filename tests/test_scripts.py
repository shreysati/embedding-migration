"""Runs scripts 12 to 22 from start to finish on small made-up data, and tests E6's compression pieces."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_e1 import toy  # noqa: E402

from src.adapters import normalize  # noqa: E402
from src.compress import codecs_for, compress  # noqa: E402
from src.fusion import MISSING, Lists, fit_line, fused, pair_scores, recode_unmigrated, rerank, tail  # noqa: E402
from src.hnsw_migration import build_hnsw  # noqa: E402
from src.migration import migrated_ids, search  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_compression_sizes_and_quality():
    rng = np.random.default_rng(0)
    centers = normalize(rng.standard_normal((40, 64)))
    vecs = normalize(centers[rng.integers(0, 40, 3000)] + 0.25 * rng.standard_normal((3000, 64))).astype(np.float32)
    q = vecs[:100]
    truth = search(vecs, q, 10)[1]
    last = 1.01
    for spec in codecs_for(64):
        out, size = compress(vecs, spec)
        assert out.shape == vecs.shape and out.dtype == np.float32
        want = {"float32": 256, "SQ8": 64, "PQ16": 16, "PQ8": 8, "PQ4": 4}[spec]
        assert want <= size < want + 25                       # codes plus this small corpus's share of the codebooks
        rec = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(search(out, q, 10)[1], truth)])
        assert rec <= last + 0.02                             # fewer bytes, never clearly better
        last = rec
    assert (compress(vecs, "float32")[0] == vecs).all()


def toy_beir(monkeypatch, mod, tmp_path, **size):
    """Point a script at toy data instead of a real dataset."""
    a, aq, b, bq, ids, qids, qrels = toy(**size)
    vecs = {("minilm", "docs"): a, ("minilm", "queries"): aq, ("bge", "docs"): b, ("bge", "queries"): bq,
            ("minilm", "log"): a[len(aq):len(aq) + 40],      # past queries that wanted other docs
            ("bge", "log"): b[len(aq):len(aq) + 40]}

    class Toy:
        name, doc_ids, query_ids, query_texts, log_ids = "toy", ids, qids, qids, [f"l{i}" for i in range(40)]
    Toy.qrels = qrels
    monkeypatch.setattr(mod, "load_beir", lambda _: Toy)
    monkeypatch.setattr(mod, "load_vectors", lambda ds, key, kind: vecs[key, kind])
    monkeypatch.setattr(mod, "results_dir", lambda _: tmp_path)


def shrunk_codes_case(shrink=0.6):
    """Migrated docs' old scores come from 'codes' that make every score 0.6 times what it was."""
    a, aq, b, bq, *_ = toy(n_docs=1000, n_q=40, d_a=16, d_b=32)
    m = migrated_ids(np.random.default_rng(0).permutation(1000), 0.4)
    u = np.setdiff1d(np.arange(1000), m)

    def one(docs, q, rows):
        s, i = search(docs[rows], q, 100)
        return s, rows[i]
    exact = Lists(one(a, aq, u), one(a, aq, m), one(b, bq, m))
    codes = (a * np.float32(shrink)).astype(np.float32)
    return exact, Lists(exact.u_old, one(codes, aq, m), exact.m_new), one(codes, aq, u), m


def test_two_lines_undo_what_the_codes_do_to_the_scores():
    exact, coded, u_coded, m = shrunk_codes_case()
    want, off, back = tail(exact), tail(coded), tail(recode_unmigrated(coded, u_coded))
    assert np.allclose(back[0], want[0], atol=1e-3) and (back[1][:, :10] == want[1][:, :10]).mean() > 0.99
    # with a single line, unmigrated docs look much better than they are and push the migrated ones out
    share = [np.isin(r[:, :10], m).mean() for _, r in (want, off)]
    assert share[1] < share[0] - 0.1


def test_recoding_leaves_missing_slots_and_single_lists_alone():
    exact, coded, u_coded, _ = shrunk_codes_case()
    s, r = (x.copy() for x in coded.u_old)
    s[0, 60:], r[0, 60:] = MISSING, -1
    out = recode_unmigrated(Lists((s, r), coded.m_old, coded.m_new), u_coded).u_old
    assert (out[0][0, 60:] == MISSING).all() and (out[0][0, :60] > MISSING).all()
    nothing_yet = Lists(exact.u_old, None, None)
    assert recode_unmigrated(nothing_yet, u_coded) is nothing_yet


def test_rerank_is_the_weighted_sum():
    a, aq, b, bq, *_ = toy(n_docs=500, n_q=20, d_a=16, d_b=32)
    whole = search(b, bq, 50)

    def old_score(rows):
        return pair_scores(a, aq, rows)
    s, r = rerank(whole, old_score, slope=1.5, weight=0.3)
    want = 0.7 * (bq @ b.T) + 0.3 * 1.5 * (aq @ a.T)
    assert np.allclose(s, np.take_along_axis(want, r, 1), atol=1e-5) and (np.diff(s, axis=1) <= 1e-6).all()
    assert (np.sort(r, axis=1) == np.sort(whole[1], axis=1)).all()             # same docs, new order
    assert (rerank(whole, old_score, slope=1.5, weight=0.0)[1] == whole[1]).all()
    # with every doc on the list, it's dual_fused without the second search, up to how the scale is fitted
    every = search(b, bq, 500)
    lists = Lists(None, search(a, aq, 100), search(b, bq, 100))
    slope = fit_line(lists.m_old[0], lists.m_new[0])[0].mean()
    both = fused(lists, old_score, lambda rows: pair_scores(b, bq, rows))[1][:, :10]
    alone = rerank(every, old_score, slope)[1][:, :10]
    assert np.mean([len(set(x) & set(y)) / 10 for x, y in zip(both, alone)]) > 0.85


def test_e5_script_runs(tmp_path, monkeypatch, capsys):
    mod = load_script("12_run_e5")
    toy_beir(monkeypatch, mod, tmp_path, n_docs=900, n_q=40, d_a=16, d_b=32)
    monkeypatch.setattr(sys, "argv", ["x", "--new-models", "bge", "--datasets", "toy", "--seeds", "2",
                                      "--ps", "0", "0.1", "0.5", "1"])
    mod.main()
    r = pd.read_csv(tmp_path / "e5_runs.csv")
    assert set(r.order) == {"random", "demand", "oracle"} and r[r.order == "random"].seed.nunique() == 2
    ends = pd.read_csv(tmp_path / "e5_ends.csv").iloc[0]
    at = r[r.order == "random"].set_index(["seed", "p", "strategy"])["ndcg@10"]
    assert at[0, 0.0, "dual_tail"] == pytest.approx(ends.stale)
    assert at[0, 1.0, "dual_tail"] == pytest.approx(ends.full_rebuild)
    assert at[0, 1.0, "dual_fused"] == pytest.approx(ends.both)
    w = pd.read_csv(tmp_path / "e5_weights.csv").set_index("old_weight")["ndcg@10"]
    assert w[0.0] == pytest.approx(ends.full_rebuild) and w[0.3] == pytest.approx(ends.both)
    assert "smallest p from which" in capsys.readouterr().out


def test_e7_script_runs_and_never_tunes_on_test_queries(tmp_path, monkeypatch, capsys):
    mod = load_script("18_run_e7")
    toy_beir(monkeypatch, mod, tmp_path, n_docs=900, n_q=40, d_a=16, d_b=32)
    ds = mod.load_beir("toy")
    seen = []
    real = mod.ndcg_by_weight
    monkeypatch.setattr(mod, "ndcg_by_weight", lambda *a: (seen.append((len(a[4]), list(a[6]))), real(*a))[1])
    monkeypatch.setattr(mod, "load_log_labels", lambda ds: {f"l{i}": {ds.doc_ids[40 + i]: 1} for i in range(40)})
    monkeypatch.setattr(sys, "argv", ["x", "--new-models", "bge", "--datasets", "toy", "--seeds", "2",
                                      "--ps", "0", "0.1", "0.5", "1"])
    mod.main()
    assert seen[0] == (900, ds.query_ids)                       # the test set, only to score the choice
    assert len(seen) == 4 and all(n == 180 and q and set(q) <= set(ds.log_ids) for n, q in seen[1:])
    r = pd.read_csv(tmp_path / "e7_runs.csv").set_index(["order", "seed", "p", "strategy"])["ndcg@10"]
    assert r["random", 0, 0.1, "tuned"] == pytest.approx(r["random", 0, 0.1, "dual_tail"])     # nothing chosen yet
    ends = pd.read_csv(tmp_path / "e7_ends.csv").iloc[0]
    assert r["demand", 0, 1.0, "tuned"] == pytest.approx(ends.tuned)
    assert r["demand", 0, 1.0, "dual_tail"] == pytest.approx(ends.full_rebuild)
    assert "how many labelled past queries" in capsys.readouterr().out


def run_e7(tmp_path, monkeypatch, *argv):
    mod = load_script("18_run_e7")
    toy_beir(monkeypatch, mod, tmp_path, n_docs=900, n_q=40, d_a=16, d_b=32)
    monkeypatch.setattr(mod, "load_log_labels", lambda ds: {f"l{i}": {ds.doc_ids[40 + i]: 1} for i in range(40)})
    monkeypatch.setattr(sys, "argv", ["x", "--new-models", "bge", "--datasets", "toy", "--seeds", "1",
                                      "--ps", "0", "0.1", "0.4", "0.8", "1", *argv])
    mod.main()


def test_e7_tune_only_gives_the_same_table_and_nothing_else(tmp_path, monkeypatch, capsys):
    run_e7(tmp_path / "all", monkeypatch)
    run_e7(tmp_path / "tune", monkeypatch, "--tune-only")
    assert {f.name for f in (tmp_path / "tune").iterdir()} == {"e7_tune_size.csv", "e7_weight_scores.csv.gz"}
    tables = [(tmp_path / d / "e7_tune_size.csv").read_text() for d in ("all", "tune")]
    assert tables[0] == tables[1] and "cautious weight" in capsys.readouterr().out
    # every query's score at every weight: enough to choose the weight again without the vectors
    w = pd.read_csv(tmp_path / "tune" / "e7_weight_scores.csv.gz").set_index("queries").filter(regex=r"^w\d")
    chosen = pd.read_csv(tmp_path / "all" / "e7_chosen.csv").set_index("order").loc["demand"]
    assert w.columns[int(w.loc["past"].mean().argmax())] == f"w{chosen.weight}"
    assert w.loc["test"].mean()["w0.0"] == pytest.approx(chosen.full_rebuild)


def test_the_cautious_weight_needs_a_reason():
    mod = load_script("18_run_e7")
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.2, (400, len(mod.WEIGHTS)))
    noise -= noise.mean(axis=0)                                # so the means are exactly what's added below
    bump = np.array([0, 0, 0, 0.002, 0, 0, 0, 0, 0, 0, 0])
    assert mod.best_weight(noise + bump) == 3 and mod.cautious_weight(noise + bump) == 0     # could be luck
    assert mod.cautious_weight(noise + 100 * bump) == 3                                      # couldn't
    hill = np.array([0, 0.1, 0.199, 0.2, 0.1, 0, 0, 0, 0, 0, 0])                             # 2 is as good as 3
    assert mod.best_weight(noise + hill) == 3 and mod.cautious_weight(noise + hill) == 2


def test_recipe_waits_until_20_percent(tmp_path, monkeypatch, capsys):
    run_e7(tmp_path, monkeypatch)
    mod = load_script("20_recipe")
    monkeypatch.setattr(mod, "results_dir", lambda old="minilm": tmp_path if old == "minilm" else tmp_path / "none")
    e7 = mod.read("e7")
    c = mod.curves(e7)
    assert (c["recipe"][0.1] == c["dual_tail"][0.0]).all()                     # still the old index
    tuned = e7[(e7.order == "demand") & (e7.strategy == "tuned") & (e7.p == 0.4)].set_index("query_id")["ndcg@10"]
    assert (c["recipe"][0.4].droplevel(mod.PAIR) == tuned.sort_index()).all()  # and then E7's recipe
    # RRF is only in there once it has been run, with ties going to the bigger side
    rrf = e7[(e7.order == "random") & (e7.strategy == "dual_rrf")].drop(columns=["order", "strategy"])
    rrf = pd.concat([rrf.assign(first=side, **{"ndcg@10": value}) for side, value in (("old", 0.2), ("new", 0.7))])
    r = mod.curves(e7, rrf)["rrf"]
    assert (r[0.1] == 0.2).all() and (r[0.8] == 0.7).all() and (r[0.0] == c["dual_tail"][0.0]).all()
    mod.main()
    t = pd.read_csv(tmp_path / "recipe_stages.csv")
    assert t.p.tolist() == [0.4, 0.8] and np.allclose(t.mean_diff, t.recipe - t.old_index)
    assert "of 2 stages" in capsys.readouterr().out


def test_rrf_ties_script_runs(tmp_path, monkeypatch, capsys):
    for name, more in (("12_run_e5", ["0", "1"]), ("19_rrf_ties", [])):       # E5 has the scores it's checked against
        mod = load_script(name)
        toy_beir(monkeypatch, mod, tmp_path, n_docs=900, n_q=40, d_a=16, d_b=32)
        monkeypatch.setattr(sys, "argv", ["x", "--new-models", "bge", "--datasets", "toy", "--seeds", "2", "--tag",
                                          "small", "--ps", "0.1", "0.8", *more])
        mod.main()
    assert "check: 160 of 160 scores are in the earlier results too, max difference 0\n" in capsys.readouterr().out
    r = pd.read_csv(tmp_path / "rrf_small_runs.csv")
    assert len(r) == 2 * 2 * 3
    m = r.groupby(["p", "first"])["ndcg@10"].mean()
    assert m[0.1, "old"] > m[0.1, "doc id"] > m[0.1, "new"]                    # few docs migrated: old first is best
    t = pd.read_csv(tmp_path / "rrf_small_tests.csv").set_index(["against", "p"])
    assert t.loc[("dual_tail", 0.1), "rrf"] == pytest.approx(m[0.1, "old"])
    assert t.loc[("dual_tail", 0.8), "rrf"] == pytest.approx(m[0.8, "new"])


def test_answers_are_limited_to_migrated_docs():
    mod = load_script("18_run_e7")
    labels = {"a": {"d1": 1, "d2": 1}, "b": {"d3": 1}}
    assert mod.answers_in(labels, ["a", "b", "no labels"], {"d1", "d9"}) == {"a": {"d1": 1}}


def test_paper_figures_from_toy_results(tmp_path, monkeypatch):
    for name, argv in (("12_run_e5", ["--seeds", "1", "--ps", "0", "0.4", "1"]), ("13_run_e6", ["--ps", "0.4"]),
                       ("15_mixed_index_diagnosis", ["--ps", "0.1", "0.5"]),
                       ("18_run_e7", ["--seeds", "1", "--ps", "0", "0.4", "1"])):
        mod = load_script(name)
        toy_beir(monkeypatch, mod, tmp_path, n_docs=1200, n_q=30, d_a=16, d_b=32)
        if name == "18_run_e7":
            answers = {f"l{i}": {mod.load_beir("toy").doc_ids[30 + i]: 1} for i in range(40)}
            monkeypatch.setattr(mod, "load_log_labels", lambda ds, a=answers: a)
        monkeypatch.setattr(sys, "argv", ["x", "--new-models", "bge", "--datasets", "fiqa", *argv])
        mod.main()
        for f in tmp_path.glob("*.csv"):       # the toy dataset is called "toy", the figures know the real names
            f.write_text(f.read_text().replace("toy,", "fiqa,"))
    figs = load_script("17_paper_figures")
    monkeypatch.setattr(figs, "results_dir", lambda old: tmp_path if old == "minilm" else tmp_path / "none")
    monkeypatch.setattr(figs, "figures_dir", lambda *_: tmp_path / "figures")
    monkeypatch.setattr(sys, "argv", ["x"])
    figs.main()
    assert {f.stem for f in (tmp_path / "figures").iterdir()} == {"paper_memory", "paper_reachability", "paper_recipe",
                                                                  "paper_when"}


def test_e6_script_runs(tmp_path, monkeypatch, capsys):
    mod = load_script("13_run_e6")
    toy_beir(monkeypatch, mod, tmp_path, n_docs=1500, n_q=60, d_a=16, d_b=32)
    monkeypatch.setattr(sys, "argv", ["x", "--new-models", "bge", "--datasets", "toy"])
    mod.main()
    r = pd.read_csv(tmp_path / "e6_runs.csv")
    assert set(r.codec) == set(codecs_for(16)) and not r.duplicated(["codec", "strategy", "lines", "p"]).any()
    assert (r[(r.codec == "float32") & (r.strategy != "rerank")]["diff"] == 0).all()
    assert r["ndcg@10"].between(0, 1).all() and r[r.strategy == "rerank"].p_holm.notna().all()
    pq = r[(r.codec == "PQ4") & (r.p == 0.8)].iloc[0]
    assert pq.old_bytes_per_doc == pytest.approx(0.2 * 64 + pq.code_bytes) and pq.new_bytes_per_doc == 0.8 * 128
    assert "two lines" in capsys.readouterr().out


def test_bottom_links_are_the_graphs_own():
    mod = load_script("15_mixed_index_diagnosis")
    vecs = normalize(np.random.default_rng(0).standard_normal((400, 16))).astype(np.float32)
    index = build_hnsw(vecs, M=4)
    links = mod.bottom_links(index)
    assert links.shape == (400, 8) and links.max() < 400
    # a search that keeps every doc it sees finds exactly what can be reached along these links
    index.hnsw.efSearch = 400
    found = set(index.search(vecs[:1], 400)[1][0].tolist()) - {-1}
    reached, todo = {index.hnsw.entry_point}, [index.hnsw.entry_point]
    while todo:
        new = {int(x) for x in links[todo.pop()] if x >= 0} - reached
        reached |= new
        todo += new
    assert found == reached


def test_cut_off_docs():
    mod = load_script("15_mixed_index_diagnosis")
    links = np.full((8, 3), -1)
    links[0, :2], links[1, :2], links[2, :2] = (1, 2), (0, 2), (0, 1)       # 0, 1, 2 all link to each other
    links[3, 0] = 0                                                         # 3 links in, but nobody links to 3
    links[2, 2] = 4                                                         # 4 can be reached from 2
    links[5, 0], links[6, 0] = 6, 5                                         # 5 and 6 only link to each other
    links[7, 0], links[0, 2] = 5, 7                                         # and 7, which leads to 5, may not be there
    assert mod.cut_off(links, np.array([5, 3, 0, 1, 2, 4, 6]), k=7).tolist() == [True, True, False, False, False,
                                                                                 False, True]
    assert not mod.cut_off(links, np.array([5, 0, 1, 2, 4, 6, 7]), k=7).any()


def test_rq2_script_runs(tmp_path, monkeypatch, capsys):
    mod = load_script("15_mixed_index_diagnosis")
    toy_beir(monkeypatch, mod, tmp_path, n_docs=800, n_q=30, d_a=16, d_b=32)
    monkeypatch.setattr(sys, "argv", ["x", "--new-models", "bge", "--datasets", "toy", "--ps", "0.1", "0.5",
                                      "--efs", "20", "50"])
    mod.main()
    r = pd.read_csv(tmp_path / "rq2_diagnosis.csv")
    assert len(r) == 2 * 2 * 2 and r[["missed", "cut_off"]].stack().between(0, 1).all()
    assert (r.n_both <= r[["n_missed", "n_cut_off"]].min(axis=1)).all()
    by_stage = r[r.ef_search == 20].groupby("p").hits.sum()
    assert (by_stage == 300).all()                            # every one of the 30 x 10 hits is in one group
    assert r[r.group == "native"].length.round(3).eq(1).all()
    assert "of the missed ones were cut off" in capsys.readouterr().out


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """The two public datasets in miniature: same docs, different order, a few docs missing from each."""
    mod = load_script("16_dbpedia_1m")
    rng = np.random.default_rng(1)
    n = 1200
    new = normalize(rng.standard_normal((n, 24))).astype(np.float32)
    old = normalize(new + 0.5 * rng.standard_normal((n, 24))).astype(np.float32)
    ids = [f"<dbpedia:{i}>" for i in range(n)]
    q_ids = [f"q{i}" for i in range(50)]
    q_new = normalize(new[:50] + 0.1 * rng.standard_normal((50, 24))).astype(np.float32)
    q_old = normalize(old[:50] + 0.1 * rng.standard_normal((50, 24))).astype(np.float32)
    files = {}
    for (repo, _), vecs, skip in ((mod.OLD, old, 5), (mod.NEW, new, 1190)):
        order = [i for i in rng.permutation(n) if i != skip]
        for f, part in enumerate(np.array_split(np.array(order), 3)):
            files[repo, f"data/train-{f}.parquet"] = ([ids[i] for i in part], vecs[part])
    monkeypatch.setattr(mod, "WORK", tmp_path / "work")
    monkeypatch.setattr(mod, "results_dir", lambda _: tmp_path / "results")
    monkeypatch.setattr(mod, "parquet_names", lambda repo, _: sorted(name for r, name in files if r == repo))
    monkeypatch.setattr(mod, "read_shard", lambda repo, name, _: files[repo, name])
    qrels = {q: {ids[i]: 2, ids[i + 100]: 0, "<dbpedia:not in our 1M>": 1} for i, q in enumerate(q_ids)}

    def load_queries():
        (tmp_path / "work").mkdir(exist_ok=True)
        return q_ids, q_ids, qrels
    monkeypatch.setattr(mod, "load_queries", load_queries)
    monkeypatch.setattr(mod, "embed_queries", lambda _: (q_old, q_new))
    return mod, ids, old, new, q_old, q_new, tmp_path


def test_scores_are_matched_by_doc_id(fake_hub):
    mod, ids, old, new, q_old, q_new, _ = fake_hub
    mod.load_queries()
    docs, s_old, s_new = mod.match_up(mod.score_files("old", *mod.OLD, q_old, 26),
                                      mod.score_files("new", *mod.NEW, q_new, 26), 50)
    assert len(docs) == 1198 and ids[5] not in docs and ids[1190] not in docs   # each is missing from one dataset
    rows = [ids.index(d) for d in docs]
    assert np.allclose(s_old, q_old @ old[rows].T, atol=1e-6) and np.allclose(s_new, q_new @ new[rows].T, atol=1e-6)


def test_the_1m_script_runs_and_can_resume(fake_hub, monkeypatch, capsys):
    mod, *_, tmp = fake_hub
    monkeypatch.setattr(sys, "argv", ["x", "--seeds", "1", "--ps", "0.2", "0.6", "1.0"])
    mod.main()
    runs = pd.read_csv(tmp / "results" / "dbpedia1m_runs.csv")
    assert set(runs.strategy) == {*mod.STRATEGIES, "stale", "full_rebuild", "both"}
    assert runs["ndcg@10"].between(0, 1).all()
    end = runs[runs.p == 1].set_index("strategy")["ndcg@10"]
    assert end["dual_tail"] == pytest.approx(end["full_rebuild"]) and end["dual_fused"] == pytest.approx(end["both"])
    first = runs.to_csv()
    (tmp / "work" / "new_01_ids.json").unlink()        # as if it had been stopped partway through a file
    monkeypatch.setattr(mod, "read_shard", (lambda f: lambda *a: (print("read again"), f(*a))[1])(mod.read_shard))
    capsys.readouterr()
    mod.main()
    assert capsys.readouterr().out.count("read again") == 1
    assert pd.read_csv(tmp / "results" / "dbpedia1m_runs.csv").to_csv() == first


@pytest.mark.parametrize("kind", ["float", "double"])
def test_reading_a_parquet_file(tmp_path, monkeypatch, kind):
    pa = pytest.importorskip("pyarrow")
    hub = pytest.importorskip("huggingface_hub")
    import pyarrow.parquet as pq
    mod = load_script("16_dbpedia_1m")
    vecs = 3 * normalize(np.random.default_rng(0).standard_normal((250, mod.DIM)))
    path = tmp_path / "part.parquet"
    column = pa.array(vecs.tolist(), type=pa.list_(pa.float32() if kind == "float" else pa.float64()))
    pq.write_table(pa.table({"_id": [f"d{i}" for i in range(250)], "emb": column, "text": ["x"] * 250}), path,
                   row_group_size=100)
    monkeypatch.setattr(hub, "hf_hub_download", lambda *a, **k: str(path))
    ids, got = mod.read_shard("someone/data", "part.parquet", "emb")
    assert ids[:2] == ["d0", "d1"] and got.dtype == np.float32 and np.allclose(got, vecs / 3, atol=1e-6)
    assert not path.exists()                                  # deleted once it's read, or the disk fills up


def test_top_is_exact_search(fake_hub):
    mod, _, old, _, q_old, *_ = fake_hub
    rows = np.sort(np.random.default_rng(0).choice(1200, 500, replace=False))
    s, r = mod.top(q_old @ old.T, rows, 20, block=7)
    want_s, want_r = search(old[rows], q_old, 20)
    assert (r == rows[want_r]).all() and np.allclose(s, want_s, atol=1e-6)
    assert mod.top(q_old @ old.T, np.array([], dtype=int)) is None


def test_encoder_timings_are_saved(tmp_path, monkeypatch, capsys):
    mod = load_script("14_cost")
    monkeypatch.setattr(mod, "encode_ms", lambda key, texts: np.full(len(texts), 5.0 if key == "minilm" else 9.0))
    path = tmp_path / "encode_ms.csv"
    mod.time_encoders(["minilm", "bge"], ["a", "b"], path)
    mod.time_encoders(["ada002", "minilm"], ["a", "b", "c"], path)         # a second run replaces a model's old row
    t = pd.read_csv(path).set_index("model")
    assert sorted(t.index) == ["bge", "minilm"] and t.ms["bge"] == 9 and t.queries["minilm"] == 3
    assert "API model, not timed" in capsys.readouterr().out


def test_cost_script_runs(tmp_path, monkeypatch, capsys):
    mod = load_script("14_cost")
    toy_beir(monkeypatch, mod, tmp_path, n_docs=1500, n_q=30, d_a=16, d_b=32)
    monkeypatch.setattr(sys, "argv", ["x", "--no-encode", "--ps", "0.05", "0.5", "0.95"])
    mod.main()
    cost = pd.read_csv(tmp_path / "cost_toy_minilm_bge.csv")
    assert set(cost.strategy) == {"stale", "full_rebuild", "dual_rrf", "dual_tail", "dual_fused", "rerank"}
    assert len(cost) == 12 and cost.set_index("strategy").loc["rerank", "searches"] == 1
    assert (cost.ms_one_core >= cost.ms_parallel - 1e-9).all() and (cost.ms_parallel > 0).all()
    q = cost.set_index(["strategy", "p"])["ndcg@10"]
    assert q["dual_tail", 0.95] > q["stale", 0.0]                 # it's measuring the right thing
    mem = pd.read_csv(tmp_path / "memory_toy_minilm_bge.csv").set_index(["setup", "p"]).bytes_per_doc
    assert mem["old index only", 0.0] > 4 * 16 and mem["new index only", 1.0] > 4 * 32
    keep, swap = (mem[label] for label in ("both indexes, old vectors kept", "both indexes, migrated ones as PQ4"))
    assert swap[1.0] < keep[1.0] - 40 and swap[0.0] > keep[0.0]      # 64 bytes of floats become a 4-byte code
    assert "missing results 0.000" in capsys.readouterr().out
    assert json.dumps(sorted(set(cost.searches))) == "[1, 2, 3]"


def test_counting_queries_that_get_better_or_worse(tmp_path, monkeypatch, capsys):
    mod = load_script("21_paper_numbers")
    scores = {"q1": (0.2, 0.9), "q2": (0.5, 0.5), "q3": (0.8, 0.1), "q4": (0.0, 0.3)}     # old index, new
    rows = [("fiqa", "te3large", order, 0, p, strategy, q, new if p == 1 else old)
            for order, strategy in (("random", "dual_tail"), ("demand", "tuned"))
            for p in (0.0, 0.4, 1.0) for q, (old, new) in scores.items()]
    t = pd.DataFrame(rows, columns=["dataset", "new_model", "order", "seed", "p", "strategy", "query_id", "ndcg@10"])
    monkeypatch.setattr(mod, "results_dir", lambda old="minilm": tmp_path / old)
    (tmp_path / "ada002").mkdir()
    (tmp_path / "minilm").mkdir()
    t.to_csv(tmp_path / "ada002" / "e7_per_query.csv.gz", index=False)
    t.assign(dataset="quora", new_model="bge").to_csv(tmp_path / "minilm" / "e7_quora_per_query.csv.gz", index=False)
    mod.single_queries()
    out = capsys.readouterr().out
    assert "full rebuild: 50% better, 25% worse (mean of 2 pairs)" in out      # q1 and q4 up, q3 down
    assert "recipe, p = 0.4: 0% better, 0% worse" in out


def test_score_scales(tmp_path, monkeypatch, capsys):
    mod = load_script("22_score_scales")
    docs = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    queries = np.array([[1, 0], [0, 1]], dtype=np.float32)            # they score 1, 0, 0.6 and 0, 1, 0.8
    got = mod.describe(docs, queries, [[0, 2], [2]])                  # best relevant ones: 1 and 0.8
    assert got["top_doc"] == 1 and got["top_relevant"] == pytest.approx(0.9)
    assert got["random_doc"] == pytest.approx(3.4 / 6)
    assert got["above_0.5"] == pytest.approx(4 / 6)
    assert mod.describe(docs, queries, [[0], []])["top_relevant"] == 1       # a query with no relevant doc is skipped

    a, aq, b, bq, ids, qids, qrels = toy(n_docs=300, n_q=20, d_a=16, d_b=32)
    vecs = {("minilm", "docs"): a, ("minilm", "queries"): aq, ("bge", "docs"): b, ("bge", "queries"): bq}
    ds = SimpleNamespace(doc_ids=ids, query_ids=qids, qrels=qrels)
    monkeypatch.setattr(mod, "load_beir", lambda name: ds)
    monkeypatch.setattr(mod, "is_cached", lambda name, key, kind: (key, kind) in vecs)
    monkeypatch.setattr(mod, "get_embeddings", lambda ds, key, kind: (vecs[key, kind], None))
    monkeypatch.setattr(mod, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--datasets", "toy"])
    mod.main()
    t = pd.read_csv(tmp_path / "score_scales.csv").set_index("model")
    assert sorted(t.index) == ["bge", "minilm"] and (t.top_doc >= t.top_relevant).all()
    assert (t.top_relevant > t.random_doc).all()
    assert "skip mpnet/toy" in capsys.readouterr().out
