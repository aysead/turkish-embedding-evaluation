# Why does the BİLGE NLI probe drop from TrMNLI to XNLI-tr? (diagnostics from the original project; reference numbers)

Setting: the probe in this repository (frozen encoder, `[u,v,|u-v|,u*v]`, multinomial LR trained on TrGLUE-MNLI) scores macro-F1 0.872 on TrMNLI-mismatched but 0.578 on XNLI-tr test. Diagnostics
were run in the original project with the same encoders (code not included here; numbers in `results/reference/nli_generalization_diag_*.json`; exploratory — XNLI-test had already
been inspected, so the unexamined XNLI-validation set was preferred). Findings:
1. **Regularisation is minor.** Extending the C grid downward moved BİLGE's optimum to C = 1e-4 and gave XNLI-test 0.595 (+0.017 [0.009, 0.026]); the gap stayed ≈ 0.28.
2. **Equal dimension.** PCA to 384 dimensions (train-only) still beats mE5 (+0.061 on XNLI test, +0.072 on XNLI validation): BİLGE's advantage is not just feature count.
3. **Most of the drop is dataset difficulty, a smaller part transfer.** With TrMNLI-trained probes the drop is 0.266 (BİLGE) / 0.269 (mE5); probes trained on XNLI-tr reach only 0.683 / 0.602 on XNLI validation, so ≈ 74 % / 70 % of the drop is the in-distribution ceiling difference and ≈ 26 % / 30 % is a transfer penalty.
4. **Hypothesis-only shortcuts exist in TrMNLI** (hypothesis-only probe 0.753 vs full 0.880; on XNLI-test 0.436 vs 0.595); premise-only probes are at chance (≈ 0.33).
5. **Cosine alone carries little NLI signal out of distribution** (BİLGE 0.690 → 0.372, mE5 0.603 → 0.348); |u−v| and u⊙v blocks carry most of the probe's signal.
6. **The error is spread across strata**: re-weighting XNLI to TrMNLI's overlap × negation × length mix explains only ≈ 8 % of the accuracy gap.
7. **Task-trained reference.** mDeBERTa-v3-base-mnli-xnli reaches 0.807 on XNLI-tr but was fine-tuned on MNLI and XNLI validation data, so it is partly in-distribution there.
Limits: single seed/split, L2 logistic only (no MLP, no fine-tuning), automatic strata, undisclosed BİLGE training data. **BİLGE is an embedding model, not an NLI classifier;** these results say how well a *linear read-out of frozen vectors* transfers, not what the model can do after task fine-tuning.
