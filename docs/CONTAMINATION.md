# Training-data contamination: what is and is not known

**BİLGE's training data are not disclosed.** The model card describes "task-diverse Turkish, English and code-related pairs", synthetic data, and de-duplication across anchors and
positives, and documents its `sts` instruction as covering semantic similarity / NLI / pair classification. NLI-style pairs were therefore very probably part of training. TrGLUE-MNLI
(machine-translated MNLI), XNLI-tr and SNLI-TR are public; **membership of these or of XQuAD/SQuAD material in BİLGE's (or mE5's) training data can be neither confirmed nor excluded.**
All results in this repository are associations measured on public benchmarks, not clean out-of-training generalisation estimates.

What the original project checked (numbers: `results/reference/trackA_contamination_results.json`; single-model outcome "NLI model predicts entailment although gold is not entailment"):
| ΔAUROC added to text + BM25 features | TrGLUE-MNLI matched | SNLI-TR dev (independent source) |
|---|---|---|
| mE5-small | +0.052 | +0.030 |
| BGE-M3 | +0.116 | +0.067 |
| **BİLGE** | **+0.146** [0.130, 0.162] | **+0.066** [0.054, 0.079] |
- BİLGE's advantage over mE5-small persists on the independent source (paired +0.036 [0.026, 0.046]): a pre-specified criterion (R1) is met. A second pre-specified pattern that would indicate MNLI-specific exposure (R2) is **not** met. This is *not* a clean bill of health: SNLI-TR is itself a public Turkish NLI training source.
- Post hoc, BİLGE's TrMNLI gain is close to the trend of general embedder quality (mE5 small/base/large, BGE-M3); it separates entailment from contradiction on the MNLI-derived set far better than peers but not on SNLI-TR.
- On author-written, never-published constructed role-reversal pairs (not distributed; reference result) BİLGE shows no advantage over mE5-small (paired differences with CIs spanning 0) — consistent with no extra generic capability, though a different task.

**Hypothesis-only evidence (this repository's NLI probe, see `GENERALIZATION.md`).** A BİLGE probe that sees only the hypothesis reaches macro-F1 0.753 on TrMNLI-mismatched (mE5: 0.676) but 0.436 on XNLI-tr: BİLGE encodes TrMNLI-style hypothesis artefacts more strongly than mE5; this is compatible with exposure to similar data *or* with simply encoding LLM-style translated hypotheses well. It cannot discriminate between the two.

**What would settle it:** a training-data list/decontamination report from the model authors, or a newly written, never-published Turkish NLI/QA set with adjudicated labels.
