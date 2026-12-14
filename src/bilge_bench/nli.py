"""Frozen-embedding NLI probes. Encoders are never updated. Features for a pair (u, v) of sentence embeddings: [u, v, |u-v|, u*v]; classifier = multinomial
logistic regression (L2, full-batch L-BFGS) trained on machine-translated MNLI (TrGLUE-MNLI) with training-only standardisation; regularisation C selected on a premise-grouped
dev split of the training set by macro-F1 (ties -> smaller C); evaluation sets are never used for selection.
Systems: lexical (10 overlap/length/negation features), *_cos (cosine only), *_probe (full features) for BİLGE-1B and mE5-small."""
from __future__ import annotations
import json, re, time
import numpy as np
import torch
from .config import CACHE, RESULTS, ensure, load_toml, pinned
from .data import prepare_nli
from .metrics import ClusterBootstrap, classification_report, macro_f1

SYSTEMS = ["lexical", "bilge_cos", "e5_cos", "e5_probe", "bilge_probe"]
EVAL_SETS = ["valid_mm", "valid_m_clean", "xnli_test", "xnli_val"]       # valid_m_all is also stored for completeness
NEG = re.compile(r"\b(değil|yok|hiç|hiçbir|asla|hayır|olmadı|olmaz|yoktur)\b|(?:ma|me)(?:z|dı|di|yacak|yecek|dık|dik)\b")


def ordered_texts(columns) -> list[str]:
    """Deterministic, process-independent order of unique texts: (length, text). (A set-order tie-break once misaligned stored vectors; see tests.)"""
    return sorted({t for col in columns for t in col}, key=lambda t: (len(t), t))


def check_alignment(stored: np.ndarray, recomputed: np.ndarray, min_cos: float = 0.99) -> float:
    """Stored vectors must agree with freshly re-encoded ones for the same texts (guards against order/cache mix-ups)."""
    c = (stored.astype(np.float32) * recomputed.astype(np.float32)).sum(1)
    m = float(c.mean()); assert m > min_cos and float(c.min()) > 0.9, f"stored embeddings are not aligned with texts (mean cos {m:.4f})"
    return m


# ------------------------------------------------------------------ embeddings
def embed_all(prep: dict, cfg: dict, device: str | None = None) -> dict:
    from .encoders import Bilge, E5
    d = ensure(CACHE / "nli"); cols = [df[c] for df in prep["all_sets"].values() for c in ("premise", "hypothesis")]; texts = ordered_texts(cols); meta = {"n_texts": len(texts)}
    if (d / "texts.json").exists():
        assert json.load(open(d / "texts.json", encoding="utf-8")) == texts, "cached text order differs: delete cache/nli first"
    else:
        json.dump(texts, open(d / "texts.json", "w", encoding="utf-8", newline="\n"), ensure_ascii=False)
    rng = np.random.default_rng(0); probe_ix = np.sort(rng.choice(len(texts), 300, replace=False))
    for name in ("bilge", "e5"):
        if (d / f"{name}.npy").exists():
            continue
        t0 = time.perf_counter(); torch.cuda.is_available() and torch.cuda.reset_peak_memory_stats()
        if name == "bilge":
            m = Bilge(cfg["bilge"]["dtype"], cfg["bilge"]["batch_size"], device); enc = lambda x: m.sts(x, cfg["bilge"]["prompt"])
        else:
            m = E5(cfg["e5"]["dtype"], cfg["e5"]["batch_size"], cfg["e5"]["max_seq_length"], device); enc = lambda x: m.encode(x, cfg["e5"]["prefix"])
        E = enc(texts); sec = time.perf_counter() - t0
        meta[name] = {"seconds": sec, "dim": int(E.shape[1]), "finite": bool(np.isfinite(E).all()), "norm_min": float(np.linalg.norm(E, axis=1).min()), "norm_max": float(np.linalg.norm(E, axis=1).max()),
                      "peak_vram_mb": (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
                      "alignment_mean_cos_resample": check_alignment(E[probe_ix], enc([texts[i] for i in probe_ix]))}
        np.save(d / f"{name}.npy", E.astype(np.float16)); m.close()
    json.dump(meta, open(d / "embed_meta.json", "w"), indent=1)
    return meta


def load_embeddings(prep: dict, device: str) -> tuple[dict, dict]:
    d = CACHE / "nli"; tid = {t: i for i, t in enumerate(json.load(open(d / "texts.json", encoding="utf-8")))}
    for df in [prep["train"], prep["dev"], *prep["eval"].values()]:
        df["u"] = df.premise.map(tid).values; df["v"] = df.hypothesis.map(tid).values
    return {n: torch.from_numpy(np.load(d / f"{n}.npy")).to(device) for n in ("bilge", "e5")}, tid


# ------------------------------------------------------------------ probes
def lexical_features(df, device) -> torch.Tensor:
    r = []
    for p, h in zip(df.pn, df.hn):
        P_, H_ = p.split(), h.split(); sp, sh = set(P_), set(H_); inter = len(sp & sh); pre = lambda s: {w[:5] for w in s}
        r.append([inter / max(len(sh), 1), inter / max(len(sp | sh), 1), len(pre(sh) & pre(sp)) / max(len(pre(sh)), 1), np.log1p(len(P_)), np.log1p(len(H_)), np.log1p(len(H_)) - np.log1p(len(P_)),
                  float(bool(NEG.search(h))), float(bool(NEG.search(p))), float(bool(NEG.search(h)) != bool(NEG.search(p))), float(bool(re.search(r"\d", h)) and not (set(re.findall(r"\d+", h)) <= set(re.findall(r"\d+", p))))])
    return torch.tensor(r, dtype=torch.float32, device=device)


def pair_features(E: torch.Tensor, u, v) -> torch.Tensor:
    a, b = E[u].float(), E[v].float()
    return torch.cat([a, b, (a - b).abs(), a * b], 1)


def cos_features(E: torch.Tensor, u, v) -> torch.Tensor:
    return (E[u].float() * E[v].float()).sum(1, keepdim=True)


def fit_logreg(X: torch.Tensor, y: torch.Tensor, C: float, iters: int = 150):
    n, d = X.shape; W = torch.zeros(d, 3, device=X.device, requires_grad=True); b = torch.zeros(3, device=X.device, requires_grad=True); lam = 1.0 / (C * n)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-10)

    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(X @ W + b, y) + 0.5 * lam * (W * W).sum(); loss.backward(); return loss
    opt.step(closure)
    return W.detach(), b.detach()


def run_probes(prep: dict, cfg: dict, device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu"); E, _ = load_embeddings(prep, device); tr, dv, ev = prep["train"], prep["dev"], prep["eval"]
    P = ensure(CACHE / "nli" / "probs"); W_dir = ensure(CACHE / "nli" / "probes"); out = {"info": prep["info"], "seed": cfg["seed"], "systems": {}}
    makers = {"lexical": lambda df: lexical_features(df, device)}
    for n in ("bilge", "e5"):
        makers[f"{n}_cos"] = (lambda n: lambda df: cos_features(E[n], df.u.values, df.v.values))(n); makers[f"{n}_probe"] = (lambda n: lambda df: pair_features(E[n], df.u.values, df.v.values))(n)
    for name in SYSTEMS:
        make = makers[name]; t0 = time.perf_counter(); torch.cuda.is_available() and torch.cuda.reset_peak_memory_stats()
        X = make(tr); mu = X.mean(0); sd = X.std(0) + 1e-6; X = (X - mu) / sd; y = torch.tensor(tr.label.values, device=device); Xd = (make(dv) - mu) / sd; yd = dv.label.values; grid, best = {}, None
        for C in cfg["c_grid"]:
            W, b = fit_logreg(X, y, C, cfg["lbfgs_max_iter"]); pd_ = torch.softmax(Xd @ W + b, 1).cpu().numpy(); f1 = macro_f1(yd, pd_.argmax(1))
            grid[str(C)] = {"dev_macro_f1": f1, "dev_nll": float(-np.log(np.clip(pd_[np.arange(len(yd)), yd], 1e-12, 1)).mean())}
            if best is None or f1 > best[0] + 1e-9:
                best = (f1, C, W, b)
        _, C, W, b = best
        for k, df in ev.items():
            np.save(P / f"{name}__{k}.npy", torch.softmax(((make(df) - mu) / sd) @ W + b, 1).cpu().numpy().astype(np.float32))
        torch.save({"W": W.cpu(), "b": b.cpu(), "mu": mu.cpu(), "sd": sd.cpu(), "C": C}, W_dir / f"{name}.pt")
        out["systems"][name] = {"selected_C": C, "at_grid_edge": bool(C in (min(cfg["c_grid"]), max(cfg["c_grid"]))), "dev_grid": grid, "dim": int(X.shape[1]), "fit_and_select_seconds": time.perf_counter() - t0,
                                "peak_vram_mb": (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None}
        print(name, "C", C, "dev macro-F1", round(best[0], 4), flush=True); del X, Xd
        torch.cuda.is_available() and torch.cuda.empty_cache()
    ensure(RESULTS); json.dump(out, open(RESULTS / "nli_probe_fit.json", "w", encoding="utf-8", newline="\n"), indent=1)
    return out


def run_reference(prep: dict, cfg: dict) -> dict:
    """Task-trained reference (NOT an embedding baseline): mDeBERTa-v3-base fine-tuned on MNLI(+XNLI dev per its card), PyTorch fp32. In-distribution for the MNLI-derived sets."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    c = pinned()["models"]["mdeberta"]; dev = "cuda" if torch.cuda.is_available() else "cpu"; tok = AutoTokenizer.from_pretrained(c["repo"], revision=c["revision"])
    m = AutoModelForSequenceClassification.from_pretrained(c["repo"], revision=c["revision"]).to(dev).eval(); order = [next(i for i, l in m.config.id2label.items() if l.lower() == n) for n in ("entailment", "neutral", "contradiction")]
    P = ensure(CACHE / "nli" / "probs"); bs = cfg["reference_mdeberta"]["batch_size"]; ml = cfg["reference_mdeberta"]["max_length"]; t0 = time.perf_counter()
    for k, df in prep["eval"].items():
        idx = np.argsort([len(a) + len(b) for a, b in zip(df.premise, df.hypothesis)]); out = []
        for s in range(0, len(df), bs):
            j = idx[s:s + bs]; e = tok(list(df.premise.values[j]), list(df.hypothesis.values[j]), truncation=True, max_length=ml, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                out.append(torch.softmax(m(**e).logits.float(), -1)[:, order].cpu().numpy())
        pr = np.concatenate(out); res = np.zeros_like(pr); res[idx] = pr; np.save(P / f"mdeberta_reference__{k}.npy", res.astype(np.float32))
    meta = {"seconds": time.perf_counter() - t0, "revision": c["revision"]}; json.dump(meta, open(CACHE / "nli" / "reference_meta.json", "w"), indent=1)
    return meta


# ------------------------------------------------------------------ analysis
def analyze(prep: dict, cfg: dict) -> dict:
    P = CACHE / "nli" / "probs"; res = {"seed": cfg["seed"], "bootstrap": cfg["bootstrap"], "label_order": ["entailment", "neutral", "contradiction"], "sets": {}, "status": "premise-cluster bootstrap; XNLI-tr validation/test are human-translated; TrGLUE-MNLI (train) is machine-translated (see docs/DATA.md)"}
    for sname, df in prep["eval"].items():
        y = df.label.values.astype(int); bs = ClusterBootstrap(df.pn.values, cfg["bootstrap"], cfg["seed"]); probs = {s: np.load(P / f"{s}__{sname}.npy") for s in SYSTEMS if (P / f"{s}__{sname}.npy").exists()}
        if (P / f"mdeberta_reference__{sname}.npy").exists():
            probs["mdeberta_reference"] = np.load(P / f"mdeberta_reference__{sname}.npy")
        S = {"n": len(y), "systems": {}, "paired_bilge_probe_minus": {}}; pred = {s: p.argmax(1) for s, p in probs.items()}
        for s, p in probs.items():
            r = classification_report(y, p); r["ci95_macro_f1"] = bs.ci(bs.macro_f1_dist(y, pred[s])); r["ci95_false_entailment_rate"] = bs.ci(bs.false_ent_dist(y, pred[s])); S["systems"][s] = r
        for s in ("lexical", "bilge_cos", "e5_cos", "e5_probe"):
            if s in pred and "bilge_probe" in pred:
                d = bs.macro_f1_dist(y, pred["bilge_probe"]) - bs.macro_f1_dist(y, pred[s])
                S["paired_bilge_probe_minus"][s] = {"macro_f1_diff": macro_f1(y, pred["bilge_probe"]) - macro_f1(y, pred[s]), "ci95": bs.ci(d)}
        res["sets"][sname] = S; print(sname, {s: round(v["macro_f1"], 3) for s, v in S["systems"].items()}, flush=True)
    ensure(RESULTS); json.dump(res, open(RESULTS / "nli_results.json", "w", encoding="utf-8", newline="\n"), indent=1)
    return res
