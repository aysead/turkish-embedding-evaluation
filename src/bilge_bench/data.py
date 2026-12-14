"""Dataset access. Raw third-party text is downloaded from the Hugging Face Hub at pinned revisions into a git-ignored cache and
verified against pinned SHA-256 hashes; it is never redistributed by this repository."""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from .config import CACHE, ROOT, ensure, pinned, sha256_file
from .textproc import norm_text, segment


def _hub_file(repo: str, filename: str, revision: str, sha256: str | None) -> Path:
    from huggingface_hub import hf_hub_download
    p = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))
    if sha256 and sha256_file(p) != sha256:
        raise RuntimeError(f"SHA-256 mismatch for {repo}/{filename}@{revision}: the downloaded file is not the pinned one")
    return p


# ------------------------------------------------------------------ XQuAD-tr retrieval collection
def load_xquad() -> tuple[dict, list[dict]]:
    """Returns (collection, questions). Collection: paragraphs [{pid,text}], sentences [{sid,pid,idx,text}]. Questions carry gold sentence/paragraph,
    the gold answer string and part in {dev, test} (parity of sha1('esv-v1|' + paragraph)). Only questions whose answer span lies inside one sentence are kept."""
    c = pinned()["datasets"]["xquad"]; df = pd.read_parquet(_hub_file(c["repo"], c["file"], c["revision"], c["sha256"]))
    ctxs = sorted(df.context.unique()); paragraphs, sentences, pid_of = [], [], {}
    for n, t in enumerate(ctxs):
        pid = f"P{n:04d}"; flat = t.replace("﻿", "").replace("\n", " "); pid_of[t] = pid; paragraphs.append({"pid": pid, "text": flat})
        for s in segment(flat):
            sentences.append({"sid": f"{pid}/s{s['idx'] + 1}", "pid": pid, "idx": s["idx"], "text": s["text"], "start": s["start"], "end": s["end"]})
    by_pid: dict = {}
    for s in sentences:
        by_pid.setdefault(s["pid"], []).append(s)
    questions = []
    for _, r in df.iterrows():
        pid = pid_of[r["context"]]; flat = r["context"].replace("﻿", "").replace("\n", " ")
        a, st = str(r["answers"]["text"][0]), int(r["answers"]["answer_start"][0])
        st -= len(r["context"][:st]) - len(r["context"][:st].replace("﻿", ""))
        g = next((s for s in by_pid[pid] if s["start"] <= st and st + len(a) <= s["end"] and flat[st:st + len(a)] == a), None)
        part = "dev" if int(hashlib.sha1(("esv-v1|" + r["context"]).encode()).hexdigest()[:8], 16) % 2 == 0 else "test"
        questions.append({"qid": r["id"], "question": r["question"], "pid": pid, "gold_sid": g["sid"] if g else None, "answer": a, "part": part})
    return {"paragraphs": paragraphs, "sentences": sentences}, questions


# ------------------------------------------------------------------ NLI sets
SET_FILES = {"trmnli_train": ("trglue", "train"), "trmnli_valid_m": ("trglue", "valid_matched"), "trmnli_valid_mm": ("trglue", "valid_mismatched"),
             "xnli_tr_test": ("xnli", "test"), "xnli_tr_val": ("xnli", "validation")}


def load_nli_sets() -> dict[str, pd.DataFrame]:
    """premise / hypothesis / label (0 entailment, 1 neutral, 2 contradiction) for TrGLUE-MNLI (machine-translated MNLI) and XNLI-tr."""
    P = pinned()["datasets"]; out = {}
    for k, (ds, split) in SET_FILES.items():
        f = P[ds]["files"][split]; p = _hub_file(P[ds]["repo"], f["path"], P[ds]["revision"], f["sha256"])
        df = pd.read_json(p, lines=True) if p.suffix == ".jsonl" else pd.read_parquet(p)
        out[k] = df[["premise", "hypothesis", "label"]].reset_index(drop=True)
    return out


def prepare_nli(seed: int, dev_modulus: int) -> dict:
    """Pre-registered data handling: normalised-pair duplicates and label-conflicting pairs removed from TRAIN; dev = premise-grouped hash split of train;
    `valid_m_clean` = matched validation without pairs/premises that occur in train. Returns frames with columns pn, hn, pair."""
    sets = load_nli_sets()
    for df in sets.values():
        df["pn"] = df.premise.map(norm_text); df["hn"] = df.hypothesis.map(norm_text); df["pair"] = df.pn + "\x1f" + df.hn
    tr = sets["trmnli_train"]; conf = tr.groupby("pair").label.nunique()
    tr = tr[~tr.pair.isin(conf[conf > 1].index)].drop_duplicates("pair").reset_index(drop=True)
    dev_mask = tr.pn.map(lambda s: int(hashlib.sha256(f"{seed}{s}".encode()).hexdigest(), 16) % dev_modulus == 0).values
    vm = sets["trmnli_valid_m"]; clean = ~(vm.pair.isin(set(tr.pair)) | vm.pn.isin(set(tr.pn))).values
    ev = {"valid_mm": sets["trmnli_valid_mm"], "valid_m_all": vm, "valid_m_clean": vm[clean].reset_index(drop=True), "xnli_test": sets["xnli_tr_test"], "xnli_val": sets["xnli_tr_val"]}
    info = {"train_pairs_raw": int(len(sets["trmnli_train"])), "train_pairs_after_dedup": int(len(tr)), "label_conflict_pairs_removed": int((conf > 1).sum()), "train_pairs_used": int((~dev_mask).sum()),
            "dev_pairs": int(dev_mask.sum()), "valid_m_clean_n": int(clean.sum()), "valid_m_overlapping_train_removed": int((~clean).sum())}
    return {"train": tr[~dev_mask].reset_index(drop=True), "dev": tr[dev_mask].reset_index(drop=True), "eval": ev, "info": info, "all_sets": sets}


REQUIRED_ROLE_FIELDS = ("query", "positive", "negative")


def load_role_items(path: str | Path | None = None) -> list[dict]:
    """Load user-supplied role-reversal items (JSON Lines with at least query/positive/negative).
    The items used in the original exploratory study are NOT distributed with this repository (authorship/redistribution rights unconfirmed)."""
    p = Path(path) if path else ROOT / pinned()["data"]["role_reversal"]["file"]
    if not p.exists():
        raise FileNotFoundError(f"No role-reversal items at {p}. They are not distributed with this repository; supply your own JSONL file "
                                f"with fields {REQUIRED_ROLE_FIELDS} (see docs/ROLE_REVERSAL.md).")
    items = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    for i, it in enumerate(items):
        miss = [k for k in REQUIRED_ROLE_FIELDS if not isinstance(it.get(k), str) or not it[k].strip()]
        if miss:
            raise ValueError(f"item {i} lacks non-empty string fields {miss}")
    return items
