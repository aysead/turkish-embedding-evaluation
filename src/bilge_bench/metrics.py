"""Ranking / classification metrics and cluster-bootstrap confidence intervals."""
from __future__ import annotations
import numpy as np


def ranks_of(M: np.ndarray) -> np.ndarray:
    """0-based rank position of every column for each row of a score matrix (higher score = better; ties -> lower column index first)."""
    order = np.argsort(-M, axis=1, kind="stable")
    r = np.empty_like(order)
    r[np.arange(M.shape[0])[:, None], order] = np.arange(M.shape[1])[None, :]
    return r


def rrf(*score_matrices: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion, equal weights: sum_s 1 / (k + rank_s)."""
    return sum(1.0 / (k + ranks_of(M) + 1) for M in score_matrices)


class ClusterBootstrap:
    """Paired percentile bootstrap resampling clusters (e.g. paragraphs or premises); the same resamples are shared by every statistic."""
    def __init__(self, clusters, B: int = 2000, seed: int = 20261214):
        ug, inv = np.unique(np.asarray(clusters), return_inverse=True)
        self.inv, self.ng, self.B = inv, len(ug), B
        self.idx = np.random.default_rng(seed).integers(0, self.ng, (B, self.ng))
        n = len(inv)
        self.M = np.zeros((self.ng, n)); self.M[inv, np.arange(n)] = 1
        self.cnt = self.M.sum(1)

    def dist(self, v) -> np.ndarray:
        s = self.M @ np.asarray(v, float)
        return s[self.idx].sum(1) / self.cnt[self.idx].sum(1)

    def _cm_boot(self, y, pred) -> np.ndarray:
        cm = np.zeros((self.ng, 9)); np.add.at(cm, (self.inv, np.asarray(y) * 3 + np.asarray(pred)), 1)
        return cm[self.idx].sum(1).reshape(self.B, 3, 3)          # (B, gold, pred)

    def macro_f1_dist(self, y, pred) -> np.ndarray:
        t = self._cm_boot(y, pred); tp = np.einsum("bii->bi", t)
        pr = tp / np.maximum(t.sum(1), 1); rc = tp / np.maximum(t.sum(2), 1)
        return np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0).mean(1)

    def false_ent_dist(self, y, pred) -> np.ndarray:
        t = self._cm_boot(y, pred)
        return t[:, 1:, 0].sum(1) / np.maximum(t[:, 1:, :].sum((1, 2)), 1)

    @staticmethod
    def ci(d: np.ndarray) -> list:
        return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

    def mean_ci(self, v) -> dict:
        v = np.asarray(v, float); lo, hi = np.percentile(self.dist(v), [2.5, 97.5])
        return {"est": float(v.mean()), "ci95": [float(lo), float(hi)]}


def macro_f1(y: np.ndarray, p: np.ndarray, n_classes: int = 3) -> float:
    f = []
    for c in range(n_classes):
        tp = ((p == c) & (y == c)).sum(); pr = tp / max((p == c).sum(), 1); rc = tp / max((y == c).sum(), 1)
        f.append(0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    return float(np.mean(f))


def false_entailment_rate(y: np.ndarray, p: np.ndarray) -> float:
    """Share of gold neutral/contradiction pairs predicted as entailment (class 0)."""
    ne = y != 0
    return float(((p == 0) & ne).sum() / max(ne.sum(), 1))


def ece(prob: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = prob.max(1); ok = prob.argmax(1) == y; e = 0.0; edges = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def confusion(y: np.ndarray, p: np.ndarray, n_classes: int = 3) -> list[list[int]]:
    cm = np.zeros((n_classes, n_classes), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    return cm.tolist()


def classification_report(y: np.ndarray, prob: np.ndarray | None = None, pred: np.ndarray | None = None) -> dict:
    pred = prob.argmax(1) if pred is None else pred
    cm = np.array(confusion(y, pred)); n = len(y)
    r = {"n": n, "accuracy": float((pred == y).mean()), "macro_f1": macro_f1(y, pred),
         "precision": [float(cm[c, c] / max(cm[:, c].sum(), 1)) for c in range(3)], "recall": [float(cm[c, c] / max(cm[c].sum(), 1)) for c in range(3)],
         "confusion_rows_gold_cols_pred": cm.tolist(), "class_order": ["entailment", "neutral", "contradiction"], "false_entailment_rate": false_entailment_rate(y, pred)}
    if prob is not None:
        r.update(nll=float(-np.log(np.clip(prob[np.arange(n), y], 1e-12, 1)).mean()), brier=float(((prob - np.eye(3)[y]) ** 2).sum(1).mean()), ece15=ece(prob, y))
    return r
