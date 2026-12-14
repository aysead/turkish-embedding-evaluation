"""Offline reproducibility smoke tests: no network, no GPU, no model weights, no private files."""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_imports_and_pinned_config():
    from bilge_bench import bm25, config, data, metrics, nli, report, retrieval, roles, textproc  # noqa: F401
    P = config.pinned()
    for k in ("bilge", "e5", "mdeberta"):
        assert re.fullmatch(r"[0-9a-f]{40}", P["models"][k]["revision"]), k
    for k in ("xquad", "trglue", "xnli"):
        assert re.fullmatch(r"[0-9a-f]{40}", P["datasets"][k]["revision"]), k
    assert "bilge.gov.tr/license" in (ROOT / "README.md").read_text(encoding="utf-8") and "Built with Bilge" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_bm25_tokenizer_variants_and_ranking():
    from bilge_bench.bm25 import BM25Index, tokenize
    w = tokenize("Leyla'yı İSTANBUL'da", "word"); assert len(w) == 2 and w[0] == "leyla'yı" and w[1].endswith("'da")
    assert tokenize("Leyla'yı gördü", "prefix5") == ["leyla", "gördü"]
    assert tokenize("Leyla'yı", "apos") == ["leyla", "yı"]
    idx = BM25Index([("a", "Ankara Türkiye'nin başkentidir"), ("b", "İzmir bir limandır"), ("c", "Konya Selçuklu başkentiydi")], "prefix5")
    assert idx.rank("Türkiye başkenti nedir")[0][0] == "a"
    assert all(s >= 0 for s in idx.score_all("herhangi bir şey").values())


def test_rrf_and_ranks():
    from bilge_bench.metrics import ranks_of, rrf
    A = np.array([[3., 2., 1.]]); B = np.array([[1., 3., 2.]])
    assert ranks_of(A).tolist() == [[0, 1, 2]]
    f = rrf(A, B, k=60)
    assert f.argmax() == 1 and np.allclose(f[0, 1], 1 / 62 + 1 / 61)


def test_sentence_splitter_and_xquad_offsets():
    from bilge_bench.textproc import segment, split_sentences
    t = "Dr. Ali geldi. Ankara'ya gitti! Sonra döndü."
    assert split_sentences(t) == ["Dr. Ali geldi.", "Ankara'ya gitti!", "Sonra döndü."]
    for s in segment(t):
        assert t[s["start"]:s["end"]] == s["text"]


def test_metrics_known_values():
    from bilge_bench.metrics import ClusterBootstrap, classification_report, ece, macro_f1
    y = np.array([0, 1, 2, 0, 1, 2]); p = np.array([0, 1, 2, 0, 2, 1])
    assert abs(macro_f1(y, p) - (1 + 0.5 + 0.5) / 3) < 1e-9
    prob = np.eye(3)[p] * 0.9 + 0.05
    r = classification_report(y, prob); assert r["confusion_rows_gold_cols_pred"][1] == [0, 1, 1]
    assert ece(np.eye(3)[y] * 1.0, y) == 0.0
    bs = ClusterBootstrap(["a", "a", "a", "b", "b", "b"], B=300, seed=1); lo, hi = bs.ci(bs.macro_f1_dist(y, y)); assert lo == hi == 1.0


def test_nli_text_order_is_process_independent_and_alignment_guard():
    from bilge_bench.nli import check_alignment, ordered_texts
    cols = [["bb", "a", "ccc", "aa"], ["a", "dd"]]
    code = "import sys; sys.path.insert(0, r'%s'); from bilge_bench.nli import ordered_texts; print(ordered_texts([['bb','a','ccc','aa'],['a','dd']]))" % (ROOT / "src")
    outs = {subprocess.run([sys.executable, "-c", code], env={"PYTHONHASHSEED": str(s), "PATH": ""}, capture_output=True, text=True).stdout for s in (1, 2, 3)}
    assert len(outs) == 1 and ordered_texts(cols) == ["a", "aa", "bb", "dd", "ccc"]
    rng = np.random.default_rng(0); E = rng.normal(size=(50, 16)).astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
    assert check_alignment(E, E + 1e-4) > 0.99
    with pytest.raises(AssertionError):
        check_alignment(E, E[::-1].copy())


def test_probe_fit_recovers_separable_problem():
    import torch
    from bilge_bench.nli import fit_logreg
    g = torch.Generator().manual_seed(0); y = torch.randint(0, 3, (600,), generator=g); X = torch.randn(600, 5, generator=g) + torch.nn.functional.one_hot(y, 5)[:, :5].float() * 3
    W, b = fit_logreg(X, y, C=1.0, iters=50)
    assert ((X @ W + b).argmax(1) == y).float().mean() > 0.9


def test_role_items_are_user_supplied_and_validated_on_load(tmp_path):
    import json, pytest
    from bilge_bench.data import load_role_items
    with pytest.raises(FileNotFoundError):
        load_role_items(tmp_path / "missing.jsonl")
    ok = tmp_path / "ok.jsonl"; ok.write_text(json.dumps({"query": "q", "positive": "p", "negative": "n"}) + "\n", encoding="utf-8")
    assert len(load_role_items(ok)) == 1
    bad = tmp_path / "bad.jsonl"; bad.write_text(json.dumps({"query": "q", "positive": ""}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_role_items(bad)


def test_role_items_are_not_shipped():
    assert not (ROOT / "data" / "role_reversal").exists() or not list((ROOT / "data" / "role_reversal").glob("*.jsonl"))


def test_offline_pipeline_smoke(tmp_path):
    from bilge_bench import retrieval
    r = retrieval.run("test", smoke=True)
    assert set(r["systems"]) == set(retrieval.SYSTEMS) and 0 < r["systems"]["bm25_prefix5"]["mrr"]["est"] <= 1


def test_result_tables_and_figures_generate_from_committed_results(tmp_path, monkeypatch):
    from bilge_bench import report
    monkeypatch.setattr(report, "FIGURES", tmp_path)
    assert "BİLGE" in report.retrieval_table() and "Macro-F1" in report.nli_table()
    made = report.figures(); assert "retrieval_mrr.png" in made and "nli_macro_f1.png" in made


def test_committed_results_match_headline_numbers():
    r = json.load(open(ROOT / "results/retrieval_test.json", encoding="utf-8"))["systems"]
    assert abs(r["bm25_prefix5"]["mrr"]["est"] - 0.787) < 0.006 and abs(r["bilge_1b"]["mrr"]["est"] - 0.859) < 0.006 and abs(r["rrf_bm25p5_bilge"]["mrr"]["est"] - 0.838) < 0.006
    n = json.load(open(ROOT / "results/nli_results.json", encoding="utf-8"))["sets"]
    assert abs(n["valid_mm"]["systems"]["bilge_probe"]["macro_f1"] - 0.872) < 0.006 and abs(n["xnli_test"]["systems"]["bilge_probe"]["macro_f1"] - 0.578) < 0.006


# patterns are assembled from fragments so that this file does not itself contain the strings it forbids
FORBIDDEN = [r"C:\\" + "Users", "C:/" + "Users", "/home/" + "user", r"hf_[A-Za-z0-9]{20,}", "AADA" + "GCI", r"@" + r"gmail\.",
             "morph" + "-scope", "MORPH" + "-SCOPE", "external" + "_local", "/m" + "nt/", "sea" + "led"]


def test_no_private_paths_tokens_or_internal_names_in_tracked_files():
    this = Path(__file__).resolve(); bad = []
    for p in ROOT.rglob("*"):
        if p.is_dir() or ".git" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts or p.suffix in {".png", ".npy", ".pt"} or p == this or "cache" in p.relative_to(ROOT).parts[:1]:
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        for pat in FORBIDDEN:
            if re.search(pat, t):
                bad.append((str(p.relative_to(ROOT)), pat))
    assert not bad, bad
