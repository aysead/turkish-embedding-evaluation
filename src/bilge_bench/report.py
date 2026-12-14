"""Builds markdown tables and figures from the committed/generated result JSON files (numbers only; no raw text is read)."""
from __future__ import annotations
import json
from .config import FIGURES, RESULTS, ensure

LABEL = {"bm25_word": "BM25 (word)", "bm25_prefix5": "BM25 prefix5", "e5_small": "mE5-small", "bilge_1b": "BİLGE-1B", "rrf_bm25p5_bilge": "RRF(BM25 prefix5 + BİLGE)", "rrf_bm25p5_e5": "RRF(BM25 prefix5 + mE5)",
         "lexical": "lexical LR", "bilge_cos": "BİLGE cosine", "e5_cos": "mE5 cosine", "e5_probe": "mE5 + LR", "bilge_probe": "BİLGE + LR", "mdeberta_reference": "mDeBERTa (task-trained, reference)", "bilge": "BİLGE-1B (cosine / probe)", "e5": "mE5-small (cosine / probe)"}
COLOR = {"bm25": "#8c8c8c", "e5": "#e69f00", "bilge": "#0072b2", "rrf": "#009e73", "lex": "#8c8c8c", "mdeberta": "#cc79a7"}


def _c(name):
    for k, v in COLOR.items():
        if name.startswith(k) or k in name:
            return v
    return "#555555"


def _f(e, d=3):
    return f"{e['est']:.{d}f} [{e['ci95'][0]:.{d}f}, {e['ci95'][1]:.{d}f}]"


def retrieval_table(parts=("test", "dev")) -> str:
    out = []
    for part in parts:
        p = RESULTS / f"retrieval_{part}.json"
        if not p.exists():
            continue
        r = json.load(open(p, encoding="utf-8")); out += [f"**{part} half (n = {r['n_questions']} questions; sentence-level evidence retrieval over 1,171 sentences)**", "",
                                                              "| System | MRR [95% CI] | Recall@1 | Recall@5 | Paragraph MRR |", "|---|---|---|---|---|"]
        for s, v in r["systems"].items():
            out.append(f"| {LABEL[s]} | {_f(v['mrr'])} | {v['recall@1']['est']:.3f} | {v['recall@5']['est']:.3f} | {v['paragraph_mrr']['est']:.3f} |")
        out += ["", "Paired MRR differences (95% paragraph-cluster bootstrap):", ""] + [f"- {k.replace('_', ' ')}: {_f(v['mrr'])}" for k, v in r["paired_differences"].items()] + [""]
    return "\n".join(out)


def _cell(r, s, sys) -> str:
    if sys == "mdeberta_reference" and s == "xnli_val":
        return "n/a (fine-tuned on this split)"
    v = r["sets"][s]["systems"][sys]; return f"{v['macro_f1']:.3f} [{v['ci95_macro_f1'][0]:.3f}, {v['ci95_macro_f1'][1]:.3f}]"


def nli_table() -> str:
    p = RESULTS / "nli_results.json"
    if not p.exists():
        return ""
    r = json.load(open(p, encoding="utf-8")); sets = [s for s in ("valid_mm", "valid_m_clean", "xnli_test", "xnli_val") if s in r["sets"]]
    names = {"valid_mm": "TrMNLI mismatched", "valid_m_clean": "TrMNLI matched (clean)", "xnli_test": "XNLI-tr test", "xnli_val": "XNLI-tr validation"}
    out = ["Macro-F1 [95% premise-cluster CI]", "", "| System | " + " | ".join(names[s] for s in sets) + " |", "|---|" + "---|" * len(sets)]
    for sys in r["sets"][sets[0]]["systems"]:
        out.append(f"| {LABEL.get(sys, sys)} | " + " | ".join(_cell(r, s, sys) for s in sets) + " |")
    out += ["", "BİLGE+LR minus mE5+LR (paired): " + "; ".join(f"{names[s]} {_f({'est': r['sets'][s]['paired_bilge_probe_minus']['e5_probe']['macro_f1_diff'], 'ci95': r['sets'][s]['paired_bilge_probe_minus']['e5_probe']['ci95']})}" for s in sets), ""]
    out += ["False-entailment rate (gold neutral/contradiction predicted entailment) and ECE (15 bins):", "", "| System | " + " | ".join(names[s] + " FER / ECE" for s in sets) + " |", "|---|" + "---|" * len(sets)]
    for sys in r["sets"][sets[0]]["systems"]:
        out.append(f"| {LABEL.get(sys, sys)} | " + " | ".join(("n/a" if (sys == "mdeberta_reference" and s == "xnli_val") else f"{r['sets'][s]['systems'][sys]['false_entailment_rate']:.3f} / " + (f"{r['sets'][s]['systems'][sys]['ece15']:.3f}" if "ece15" in r['sets'][s]['systems'][sys] else "-")) for s in sets) + " |")
    out += ["", "Confusion matrices (rows gold, columns predicted: entailment, neutral, contradiction):", ""]
    for s in sets:
        for sys in ("bilge_probe", "e5_probe"):
            if sys in r["sets"][s]["systems"]:
                out.append(f"- {names[s]}, {LABEL[sys]}: {r['sets'][s]['systems'][sys]['confusion_rows_gold_cols_pred']}")
    return "\n".join(out) + "\n"


def role_table() -> str:
    p = RESULTS / "role_reversal_exploratory.json"
    if not p.exists():
        p = RESULTS / "reference" / "role_reversal_exploratory_items_not_distributed.json"
    if not p.exists():
        return ""
    r = json.load(open(p, encoding="utf-8")); out = [f"EXPLORATORY - constructed, not human-validated (n = {r['n_items']} units; items not distributed, numbers cannot be re-derived from this repository unless you supply comparable items)", "", "| System | Pair accuracy (cosine) | Pair accuracy (P(entail)) | Negatives predicted entailment |", "|---|---|---|---|"]
    for s, v in r["systems"].items():
        out.append(f"| {LABEL.get(s, s)} | {_f(v['pair_accuracy_cosine']) if 'pair_accuracy_cosine' in v else '-'} | {_f(v['pair_accuracy_P_entail']) if 'pair_accuracy_P_entail' in v else '-'} | {v['negatives_predicted_entailment_rate']:.3f} |" if "negatives_predicted_entailment_rate" in v
                   else f"| {LABEL.get(s, s)} | {_f(v['pair_accuracy_cosine'])} | - | - |")
    return "\n".join(out) + "\n"


def figures() -> list[str]:
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ensure(FIGURES); made = []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # retrieval
    rs = {part: json.load(open(RESULTS / f"retrieval_{part}.json", encoding="utf-8")) for part in ("dev", "test") if (RESULTS / f"retrieval_{part}.json").exists()}
    if rs:
        fig, axes = plt.subplots(1, len(rs), figsize=(5.2 * len(rs), 3.8), sharey=True); axes = [axes] if len(rs) == 1 else axes
        for ax, (part, r) in zip(axes, rs.items()):
            names = list(r["systems"]); est = [r["systems"][s]["mrr"]["est"] for s in names]; err = [[r["systems"][s]["mrr"]["est"] - r["systems"][s]["mrr"]["ci95"][0] for s in names], [r["systems"][s]["mrr"]["ci95"][1] - r["systems"][s]["mrr"]["est"] for s in names]]
            ax.barh(range(len(names)), est, xerr=err, color=[_c(s) for s in names], capsize=2); ax.set_yticks(range(len(names))); ax.set_yticklabels([LABEL[s] for s in names]); ax.invert_yaxis(); ax.set_xlim(0.5, 1.02)
            for i, s_ in enumerate(names):
                ax.text(r["systems"][s_]["mrr"]["ci95"][1] + 0.008, i, f"{est[i]:.3f}", va="center", fontsize=8)
            ax.set_title(f"XQuAD-tr {part} (n={r['n_questions']})"); ax.set_xlabel("Sentence-level MRR (95% CI)")
        fig.tight_layout(); fig.savefig(FIGURES / "retrieval_mrr.png", dpi=160); plt.close(fig); made.append("retrieval_mrr.png")
    # NLI
    if (RESULTS / "nli_results.json").exists():
        r = json.load(open(RESULTS / "nli_results.json", encoding="utf-8")); sets = [("valid_mm", "TrMNLI\nmismatched"), ("valid_m_clean", "TrMNLI\nmatched (clean)"), ("xnli_test", "XNLI-tr\ntest")]; sets = [s for s in sets if s[0] in r["sets"]]
        systems = [s for s in ("lexical", "bilge_cos", "e5_cos", "e5_probe", "bilge_probe", "mdeberta_reference") if s in r["sets"][sets[0][0]]["systems"]]
        fig, ax = plt.subplots(figsize=(8.5, 4)); w = 0.8 / len(systems)
        for k, s in enumerate(systems):
            est = [r["sets"][d]["systems"][s]["macro_f1"] for d, _ in sets]; ci = [r["sets"][d]["systems"][s]["ci95_macro_f1"] for d, _ in sets]
            ax.bar([i + k * w for i in range(len(sets))], est, w, yerr=[[e - c[0] for e, c in zip(est, ci)], [c[1] - e for e, c in zip(est, ci)]], label=LABEL[s], color=_c(s), alpha=0.35 if "cos" in s or s == "lexical" else 1.0, capsize=2)
        ax.set_xticks([i + 0.4 - w / 2 for i in range(len(sets))]); ax.set_xticklabels([t for _, t in sets]); ax.set_ylabel("Macro-F1 (95% CI)"); ax.set_ylim(0.2, 1.0); ax.axhline(1 / 3, color="k", lw=0.6, ls=":")
        ax.set_title("Frozen-embedding NLI probes trained on TrMNLI"); ax.legend(fontsize=7, ncol=2, frameon=False); fig.tight_layout(); fig.savefig(FIGURES / "nli_macro_f1.png", dpi=160); plt.close(fig); made.append("nli_macro_f1.png")
    return made


def write_all() -> None:
    parts = [("Retrieval", retrieval_table()), ("NLI probes", nli_table()), ("Role reversal (exploratory)", role_table())]
    (RESULTS / "tables.md").write_text("\n\n".join(f"## {t}\n\n{b}" for t, b in parts if b), encoding="utf-8", newline="\n"); figures()
