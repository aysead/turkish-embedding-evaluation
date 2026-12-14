# Methods summary (what the code does)

**Retrieval.** Corpus: XQuAD-tr's 240 paragraphs (1,171 sentences). For each eligible question (answer span inside one sentence) rank all sentences (primary) and all paragraphs; gold = answer sentence/paragraph.
Systems: BM25 (k1 = 1.2, b = 0.75; `word` and `prefix5` tokenisation), multilingual-e5-small (`query: `/`passage: ` prefixes, max length 512, cosine), BİLGE-embedding-1B (bf16, `query` prompt for questions,
no prompt for documents, cosine), and **reciprocal-rank-fusion hybrids** (equal weights, k = 60, never tuned): BM25-prefix5 + BİLGE and BM25-prefix5 + mE5. Metrics: MRR, Recall@1/3/5 and the paragraph analogues;
95 % paragraph-cluster percentile bootstrap (2,000 resamples, shared across systems → paired differences). dev (564 questions) / test (623) are a fixed hash split of paragraphs.
History: in the original project the dev half was used first for a pre-registered go/no-go decision and the test half opened once afterwards; BM25 results on both halves had been seen earlier. Nothing was tuned on either half.

**NLI probes.** Encode each unique sentence once; pair features `[u, v, |u−v|, u⊙v]` (BİLGE 8,192-d, mE5 1,536-d); multinomial logistic regression (L2, full-batch L-BFGS, 150 iterations) trained on
146,643 TrGLUE-MNLI pairs after removing duplicates/label conflicts; features standardised with training statistics; C ∈ {0.001, 0.01, 0.1, 1, 10} chosen by macro-F1 on a premise-grouped dev split (16,014 pairs, ties → smaller C).
Evaluation: TrMNLI mismatched/matched (matched "clean" removes 575 pairs overlapping training premises), XNLI-tr test/validation. Extra baselines: cosine-only LR and a 10-feature lexical LR.
The optional mDeBERTa-v3 reference is a *task-trained* classifier (fine-tuned on MNLI + XNLI by its authors) and is reported separately.

**BİLGE is an embedding model, not an off-the-shelf NLI classifier**: the probe adds a small trained linear layer on frozen vectors.
