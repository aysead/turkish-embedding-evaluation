"""Text normalisation and a conservative deterministic Turkish sentence splitter."""
from __future__ import annotations
import re, unicodedata

_ABBR = re.compile(r"(?:\b(?:vb|vs|bkz|örn|yy|Dr|Prof|Doç|St|No|ö|d|c|M\.Ö|M\.S)\.)$")
_SENT_END = re.compile(r"(?<=[.!?…])\s+(?=[\"“'(]?[A-ZÇĞİÖŞÜ0-9])")


def norm_text(s: str) -> str:
    """NFKC, lower-case, collapsed whitespace; used for duplicate/overlap and premise-grouping keys."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).lower()).strip()


def answer_norm(s: str) -> str:
    """Turkish-aware lower-casing and punctuation stripping for answer-string matching."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.replace("İ", "i").replace("I", "ı").lower())).strip()


def split_sentences(text: str) -> list[str]:
    parts = [p for p in _SENT_END.split(text.replace("\n", " ")) if p.strip()]
    merged: list[str] = []
    for p in parts:
        if merged and (_ABBR.search(merged[-1]) or re.search(r"(?:^|\s)[A-ZÇĞİÖŞÜ]\.$", merged[-1]) or re.search(r"\b(?:\d{1,2}|[IVX]{1,4})\.$", merged[-1])):
            merged[-1] += " " + p
        else:
            merged.append(p)
    return [m.strip() for m in merged]


def segment(passage: str) -> list[dict]:
    """Sentences with character offsets into the passage (newline -> space is length preserving)."""
    flat = passage.replace("\n", " ")
    out, pos = [], 0
    for n, s in enumerate(split_sentences(passage)):
        i = flat.find(s, pos)
        if i < 0:
            raise ValueError("segmentation is not offset preserving")
        out.append({"idx": n, "start": i, "end": i + len(s), "text": s})
        pos = i + len(s)
    return out
