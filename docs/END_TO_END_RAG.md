# Does the retrieval improvement reach RAG answers? Not shown (reference numbers from the original project)

A paired end-to-end comparison on 200 XQuAD-tr test questions kept everything except the retriever fixed: BM25-prefix5 vs BİLGE-1B (same 1,171-sentence pool, top-3 sentences) → the
same small instruction-tuned generator (Qwen3-0.6B int8, greedy, 48 tokens) → the same NLI verifier (mDeBERTa, entailment threshold 0.5). Numbers: `results/reference/rag_end_to_end_results.json`.
| | BM25 prefix5 | BİLGE | difference (95% CI) |
|---|---|---|---|
| MRR | 0.777 | 0.827 | +0.050 [0.008, 0.093] |
| Answer string in top-3 evidence | 0.855 | 0.900 | +0.045 [−0.009, 0.097] |
| **Generated-answer accuracy** (string match) | 0.310 | 0.340 | **+0.030 [−0.047, 0.105]** |
Item level: answer wrong→right 29, right→wrong 23 (exact McNemar p = 0.49). Even with the answer in the evidence the 0.6B generator answered correctly only ≈ 37 % of the time, and the
verifier accepted ≈ 2/3 of wrong answers — the downstream components, not retrieval, limit end-to-end quality. Labels are weak (answer-string match), the questions had been inspected before, N = 200 cannot resolve effects below ≈ 0.08.
**Conclusion: the retrieval gain has not been shown to improve end-to-end RAG answer correctness or verification.** The end-to-end code is not part of this repository.
