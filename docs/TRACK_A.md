# Related research (not reproduced here): Track A error diagnostics

A companion analysis in the original research project asked whether embedding cosines help identify *shared false-entailment errors* of three Turkish NLI models on
TrGLUE-MNLI matched validation items (premise-grouped out-of-fold logistic regression, premise-cluster bootstrap). In that analysis BİLGE's cosine alone gave AUROC ≈ 0.90 for
identifying the 609 items on which all three NLI models predicted entailment although the gold label was not entailment (mE5-small and BM25 features were weaker).
**The executable code is deliberately excluded**: it depends on frozen per-item outputs of three NLI models, on a project-internal item registry stored beside restricted
annotation material, and on raw third-party text. It cannot be separated and reproduced without copying that project. Summary figures are cited in the README as related work only;
`results/reference/trackA_contamination_results.json` contains the aggregate contamination-check numbers (see `CONTAMINATION.md`).
Limitations: single task family (MNLI-derived items), diagnostic AUROC is not comparable to classification macro-F1, no independent held-out partition, BİLGE training data undisclosed.
