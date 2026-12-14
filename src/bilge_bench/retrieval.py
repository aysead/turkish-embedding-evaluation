"""Turkish evidence retrieval on XQuAD-tr: BM25 (word, prefix5), mE5-small, BİLGE-1B and equal-weight reciprocal-rank-fusion hybrids.
Sentence level = rank all sentences of the collection for each question (gold = the sentence containing the annotated answer span, primary).
Paragraph level = rank all paragraphs (gold = the answer's paragraph)."""
from __future__ import annotations
import json, platform, time
import numpy as np
from .bm25 import BM25Index
from .config import RESULTS, ensure, load_toml, pinned
from .data import load_xquad
from .metrics import ClusterBootstrap, ranks_of, rrf

SYSTEMS = ["bm25_word", "bm25_prefix5", "e5_small", "bilge_1b", "rrf_bm25p5_bilge", "rrf_bm25p5_e5"]
PAIRS = [("bilge_1b", "bm25_prefix5"), ("bilge_1b", "e5_small"), ("e5_small", "bm25_prefix5"), ("rrf_bm25p5_bilge", "bm25_prefix5"), ("rrf_bm25p5_bilge", "bilge_1b"), ("rrf_bm25p5_bilge", "rrf_bm25p5_e5"), ("bm25_prefix5", "bm25_word")]


def bm25_matrix(variant, ids, texts, queries, k1, b):
    idx = BM25Index(list(zip(ids, texts)), variant, k1, b); pos = {d: i for i, d in enumerate(ids)}; M = np.zeros((len(queries), len(ids)), np.float32)
    for qi, q in enumerate(queries):
        for d, sc in idx.score_all(q).items():
            M[qi, pos[d]] = sc
    return M


def evaluate(col: dict, qs: list[dict], dense: dict, cfg: dict) -> dict:
    """dense = {"e5_small": (query_vectors, sentence_vectors, paragraph_vectors), "bilge_1b": (...)}; returns the result dict (numbers only)."""
    sid_ix = {s["sid"]: i for i, s in enumerate(col["sentences"])}; pid_ix = {p["pid"]: i for i, p in enumerate(col["paragraphs"])}
    sids, stext = [s["sid"] for s in col["sentences"]], [s["text"] for s in col["sentences"]]; pids, ptext = [p["pid"] for p in col["paragraphs"]], [p["text"] for p in col["paragraphs"]]
    Q = [q["question"] for q in qs]; gold_s = np.array([sid_ix[q["gold_sid"]] for q in qs]); gold_p = np.array([pid_ix[q["pid"]] for q in qs]); t = {}
    S = {}
    for v in ("word", "prefix5"):
        t0 = time.perf_counter(); S[f"bm25_{v}"] = {"sent": bm25_matrix(v, sids, stext, Q, cfg["bm25_k1"], cfg["bm25_b"]), "para": bm25_matrix(v, pids, ptext, Q, cfg["bm25_k1"], cfg["bm25_b"])}; t[f"bm25_{v}_seconds"] = time.perf_counter() - t0
    for name, (q, s, p) in dense.items():
        S[name] = {"sent": q @ s.T, "para": q @ p.T}
    for g in ("sent", "para"):
        S.setdefault("rrf_bm25p5_bilge", {})[g] = rrf(S["bm25_prefix5"][g], S["bilge_1b"][g], k=cfg["rrf_k"])
        S.setdefault("rrf_bm25p5_e5", {})[g] = rrf(S["bm25_prefix5"][g], S["e5_small"][g], k=cfg["rrf_k"])
    n = len(qs); per = {}
    for name, d in S.items():
        rs = ranks_of(d["sent"])[np.arange(n), gold_s] + 1; rp = ranks_of(d["para"])[np.arange(n), gold_p] + 1
        top_par = np.array([pid_ix[col["sentences"][i]["pid"]] for i in d["sent"].argmax(1)])
        per[name] = {"mrr": 1.0 / rs, "recall@1": (rs <= 1) * 1.0, "recall@3": (rs <= 3) * 1.0, "recall@5": (rs <= 5) * 1.0, "paragraph_recall@1_via_top_sentence": (top_par == gold_p) * 1.0,
                     "paragraph_mrr": 1.0 / rp, "paragraph_recall@1": (rp <= 1) * 1.0}
    bs = ClusterBootstrap([q["pid"] for q in qs], cfg["bootstrap"], cfg["seed"])
    res = {"n_questions": n, "systems": {s: {k: bs.mean_ci(v) for k, v in per[s].items()} for s in SYSTEMS}, "paired_differences": {}, "runtime_seconds": t}
    for a, b in PAIRS:
        res["paired_differences"][f"{a} - {b}"] = {k: bs.mean_ci(per[a][k] - per[b][k]) for k in ("mrr", "recall@1", "recall@5", "paragraph_mrr")}
    return res


def run(part: str, smoke: bool = False) -> dict:
    cfg = load_toml("retrieval.toml"); P = pinned()
    if smoke:
        from .smoke import tiny_collection, HashingEncoder
        col, qs = tiny_collection(); enc = HashingEncoder(); meta = {"mode": "smoke (synthetic corpus, hashing encoder)"}
        dense = {}
        for name in ("e5_small", "bilge_1b"):
            dense[name] = (enc.encode([q["question"] for q in qs]), enc.encode([s["text"] for s in col["sentences"]]), enc.encode([p["text"] for p in col["paragraphs"]]))
        return {"meta": meta, **evaluate(col, qs, dense, {**cfg, "bootstrap": 200})}
    import torch
    from .encoders import Bilge, E5
    col, allq = load_xquad(); qs = [q for q in allq if q["gold_sid"] is not None and q["part"] == part]; Q = [q["question"] for q in qs]
    stext, ptext = [s["text"] for s in col["sentences"]], [p["text"] for p in col["paragraphs"]]; dense, meta = {}, {"mode": "full"}
    cuda = torch.cuda.is_available(); meta["device"] = torch.cuda.get_device_name(0) if cuda else "cpu"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); e = E5("float32", cfg["e5"]["batch_size"], cfg["e5"]["max_seq_length"]); q = e.encode(Q, cfg["e5"]["query_prefix"]); s = e.encode(stext, cfg["e5"]["passage_prefix"]); p = e.encode(ptext, cfg["e5"]["passage_prefix"])
    dense["e5_small"] = (q, s, p); meta["e5_encode_seconds"] = time.perf_counter() - t0; e.close()
    t0 = time.perf_counter(); b = Bilge(cfg["bilge"]["dtype"], cfg["bilge"]["batch_size"]); meta["bilge_load_seconds"] = time.perf_counter() - t0
    t0 = time.perf_counter(); q = b.queries(Q, cfg["bilge"]["query_prompt"]); s = b.documents(stext); p = b.documents(ptext)
    if cuda:
        torch.cuda.synchronize(); meta["peak_vram_mb_after_bilge"] = torch.cuda.max_memory_allocated() / 2**20
    meta["bilge_encode_seconds"] = time.perf_counter() - t0; meta["bilge_vector_storage_mb_fp32"] = float((q.nbytes + s.nbytes + p.nbytes) / 2**20); dense["bilge_1b"] = (q, s, p); b.close()
    meta.update(torch=torch.__version__, python=platform.python_version(), models={k: P["models"][k]["revision"] for k in ("bilge", "e5")}, dataset_revision=P["datasets"]["xquad"]["revision"], part=part)
    r = {"meta": meta, **evaluate(col, qs, dense, cfg)}
    ensure(RESULTS); json.dump(r, open(RESULTS / f"retrieval_{part}.json", "w", encoding="utf-8", newline="\n"), indent=1)
    return r
