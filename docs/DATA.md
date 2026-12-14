# Data: sources, preparation and what is (not) included

| Dataset | What the code does | Download | Notes |
|---|---|---|---|
| XQuAD-tr | 240 paragraphs split into 1,171 sentences; 1,190 questions, 1,187 whose answer span lies in one sentence; **dev 564 / test 623** by parity of `sha1("esv-v1|" + paragraph)` | `huggingface_hub` at the pinned revision, SHA-256 verified | Professional Turkish translation of SQuAD v1.1 dev (English Wikipedia) |
| TrGLUE-MNLI | train 165,212 pairs (162,657 after removing normalised duplicates and label-conflicting pairs; 10 % premise-grouped dev), valid matched 9,200 (8,625 after removing pairs/premises seen in train = "clean"), valid mismatched 9,200 | same | Machine-translated MNLI (LLM-assisted translation per the dataset card) |
| XNLI-tr | test 5,010, validation 2,490 | same | Human-translated XNLI dev/test (CC BY-NC 4.0 upstream) |
Labels everywhere: 0 entailment, 1 neutral, 2 contradiction.
**Provenance caveat.** TrGLUE-MNLI and XNLI-tr are both translations of English MNLI/XNLI material; exact-string overlap between XNLI-tr test and TrGLUE-MNLI train is 0 pairs, but
source-level (English) overlap cannot be detected from Turkish strings. Overlap of XQuAD sentences/questions with the NLI sets is 0 exact strings.
**Not included:** raw text of any of the three datasets, vectors, model weights, per-example predictions. `cache/` (git-ignored) holds everything downloaded or computed locally.
