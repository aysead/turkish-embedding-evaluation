"""Okapi BM25 (Lucene-style non-negative idf) with Turkish normalisation. Pure standard library, deterministic.

Variants: ``word`` (letter/digit runs, apostrophe kept inside a token), ``apos`` (split at the apostrophe) and ``prefix5``
(first five characters of each word token, a crude Turkish stemmer). No stop-words, no morphological analyser.
score(q,d) = sum over distinct query terms t of idf(t) * tf * (k1+1) / (tf + k1 * (1 - b + b * |d| / avgdl)), idf = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)).
"""
from __future__ import annotations
import math, unicodedata
from collections import Counter

VARIANTS = ("word", "apos", "prefix5")
_APOS = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).translate(_APOS).replace("İ", "i").replace("I", "ı").lower()


def tokenize(text: str, variant: str = "word") -> list[str]:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    t = normalize(text)
    toks, cur = [], []
    for i, ch in enumerate(t):
        if ch.isalnum() or (ch == "'" and cur and i + 1 < len(t) and t[i + 1].isalnum()):
            cur.append(ch)
        elif cur:
            toks.append("".join(cur)); cur = []
    if cur:
        toks.append("".join(cur))
    if variant == "apos":
        toks = [p for tk in toks for p in tk.split("'") if p]
    elif variant == "prefix5":
        toks = [tk.replace("'", "")[:5] for tk in toks]
    return toks


class BM25Index:
    def __init__(self, docs: list[tuple[str, str]], variant: str = "word", k1: float = 1.2, b: float = 0.75):
        ids = [d for d, _ in docs]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate doc ids")
        self.variant, self.k1, self.b = variant, k1, b
        self.tf = {d: Counter(tokenize(t, variant)) for d, t in docs}
        self.len = {d: sum(c.values()) for d, c in self.tf.items()}
        self.N = len(docs)
        self.avgdl = sum(self.len.values()) / self.N if self.N else 0.0
        self.df = Counter(t for c in self.tf.values() for t in c)

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def score(self, query: str, doc_id: str) -> float:
        tf, dl = self.tf[doc_id], self.len[doc_id]
        if dl == 0 or self.avgdl == 0:
            return 0.0
        s = 0.0
        for t in set(tokenize(query, self.variant)):
            f = tf.get(t, 0)
            if f:
                s += self.idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def score_all(self, query: str) -> dict:
        return {d: self.score(query, d) for d in self.tf}

    def rank(self, query: str) -> list[tuple[str, float]]:
        return sorted(self.score_all(query).items(), key=lambda kv: (-kv[1], kv[0]))
