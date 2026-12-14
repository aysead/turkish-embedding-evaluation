"""Offline smoke-test fixtures: a tiny synthetic Turkish-like collection and a deterministic hashing encoder (no downloads, no GPU)."""
from __future__ import annotations
import hashlib
import numpy as np

_FACTS = [("Ankara", "Türkiye'nin başkentidir"), ("İzmir", "Ege Denizi kıyısında bir limandır"), ("Konya", "Selçuklu devletinin başkentiydi"), ("Bursa", "Osmanlı devletinin ilk başkentiydi"),
          ("Van", "büyük bir gölün kıyısında yer alır"), ("Sivas", "Kızılırmak havzasında bulunur")]


def tiny_collection():
    paragraphs, sentences, qs = [], [], []
    for i, (city, fact) in enumerate(_FACTS):
        pid = f"P{i:04d}"; s1 = f"{city} {fact}."; s2 = f"{city} şehrinde birçok tarihi yapı bulunmaktadır."
        paragraphs.append({"pid": pid, "text": f"{s1} {s2}"})
        for j, s in enumerate((s1, s2)):
            sentences.append({"sid": f"{pid}/s{j + 1}", "pid": pid, "idx": j, "text": s})
        for rep in range(2):   # two questions per paragraph so cluster bootstrap has structure
            qs.append({"qid": f"q{i}{rep}", "question": f"{city} hakkında bilgi: {fact.split()[0]}?" if rep else f"{city} nedir?", "pid": pid, "gold_sid": f"{pid}/s1", "answer": fact.split()[0], "part": "test"})
    return {"paragraphs": paragraphs, "sentences": sentences}, qs


class HashingEncoder:
    """Character-trigram feature hashing into 256 dims, L2-normalised."""
    def encode(self, texts, dim: int = 256):
        out = np.zeros((len(texts), dim), np.float32)
        for i, t in enumerate(texts):
            t = f"  {t.lower()}  "
            for k in range(len(t) - 2):
                out[i, int(hashlib.md5(t[k:k + 3].encode()).hexdigest(), 16) % dim] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
