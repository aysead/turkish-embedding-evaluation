"""EXPLORATORY role-reversal / voice / negation / scope evaluation on USER-SUPPLIED constructed minimal-pair items (the original study used 480 units, 240 pairs x 2 directions, six families; those items are not distributed).
Items are (query, positive, negative): `positive` keeps the participants' roles (e.g. a scrambled word order or active/passive alternation), `negative` reverses or negates them.
Status: CONSTRUCTED / PROVISIONAL - generated automatically from hand-written templates, NOT human-validated; the intended relations may be ambiguous in Turkish
(free word order, pro-drop, focus particles). Numbers are therefore descriptive of the constructed set, not accuracy against human gold."""
from __future__ import annotations
import json
import numpy as np
import torch
from .config import CACHE, RESULTS, ensure, load_toml, pinned
from .data import load_role_items
from .metrics import ClusterBootstrap


def _pair_acc(sp, sn):
    return (sp > sn).astype(float) + 0.5 * (sp == sn)


def run(device: str | None = None, with_probes: bool = True, with_reference: bool = True) -> dict:
    from .encoders import Bilge, E5
    cfg = load_toml("role_reversal.toml"); nli_cfg = load_toml("nli.toml"); device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    items = load_role_items(); sents = sorted({x for it in items for x in (it["query"], it["positive"], it["negative"])}); sid = {s: i for i, s in enumerate(sents)}
    q = np.array([sid[i["query"]] for i in items]); p = np.array([sid[i["positive"]] for i in items]); n = np.array([sid[i["negative"]] for i in items])
    fam = np.array([i["family"] for i in items]); clusters = [i["cluster"] for i in items]; bs = ClusterBootstrap(clusters, cfg["bootstrap"], cfg["seed"])
    b = Bilge("bfloat16", cfg["batch_size"], device); E = {"bilge": b.sts(sents, cfg["bilge_prompt"])}; b.close()
    e = E5("float32", cfg["batch_size"], nli_cfg["e5"]["max_seq_length"], device); E["e5"] = e.encode(sents, cfg["e5_prefix"]); e.close()
    res = {"status": "EXPLORATORY; constructed provisional items; NOT human-validated NLI gold", "n_items": len(items), "systems": {}}; S = {}
    for name, M in E.items():
        S[name] = {"cos_pos": (M[q] * M[p]).sum(1), "cos_neg": (M[q] * M[n]).sum(1)}
    if with_probes:
        pr_dir = CACHE / "nli" / "probes"
        for name in ("bilge", "e5"):
            f = pr_dir / f"{name}_probe.pt"
            if not f.exists():
                continue
            pp = torch.load(f); M = torch.from_numpy(E[name]).to(device)
            feats = lambda a, c: torch.cat([M[a], M[c], (M[a] - M[c]).abs(), M[a] * M[c]], 1)
            prob = lambda a, c: torch.softmax(((feats(a, c) - pp["mu"].to(device)) / pp["sd"].to(device)) @ pp["W"].to(device) + pp["b"].to(device), 1).cpu().numpy()
            S[name]["pos"], S[name]["neg"] = prob(q, p), prob(q, n)
    if with_reference:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        c = pinned()["models"]["mdeberta"]; tk = AutoTokenizer.from_pretrained(c["repo"], revision=c["revision"]); mm = AutoModelForSequenceClassification.from_pretrained(c["repo"], revision=c["revision"]).to(device).eval()
        order = [next(i for i, l in mm.config.id2label.items() if l.lower() == nme) for nme in ("entailment", "neutral", "contradiction")]

        def a0(a, cc):
            o = []
            for s in range(0, len(a), 64):
                enc = tk([sents[i] for i in a[s:s + 64]], [sents[i] for i in cc[s:s + 64]], truncation=True, max_length=256, padding=True, return_tensors="pt").to(device)
                with torch.no_grad():
                    o.append(torch.softmax(mm(**enc).logits.float(), -1)[:, order].cpu().numpy())
            return np.concatenate(o)
        S["mdeberta_reference"] = {"pos": a0(q, p), "neg": a0(q, n)}
    for name, d in S.items():
        r = {"by_family": {}}
        if "cos_pos" in d:
            a = _pair_acc(d["cos_pos"], d["cos_neg"]); r["pair_accuracy_cosine"] = bs.mean_ci(a)
        if "pos" in d:
            a2 = _pair_acc(d["pos"][:, 0], d["neg"][:, 0]); r["pair_accuracy_P_entail"] = bs.mean_ci(a2); r["negatives_predicted_entailment_rate"] = float((d["neg"].argmax(1) == 0).mean()); r["positives_predicted_entailment_rate"] = float((d["pos"].argmax(1) == 0).mean())
        for f in sorted(set(fam)):
            mk = fam == f; r["by_family"][f] = {"n": int(mk.sum())}
            if "cos_pos" in d:
                r["by_family"][f]["pair_acc_cosine"] = float(a[mk].mean())
            if "pos" in d:
                r["by_family"][f].update(pair_acc_P_entail=float(a2[mk].mean()), negatives_predicted_entailment=float((d["neg"][mk].argmax(1) == 0).mean()), positives_predicted_entailment=float((d["pos"][mk].argmax(1) == 0).mean()))
        res["systems"][name] = r
    ensure(RESULTS); json.dump(res, open(RESULTS / "role_reversal_exploratory.json", "w", encoding="utf-8", newline="\n"), indent=1)
    return res
