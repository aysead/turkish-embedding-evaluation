# BİLGE Embeddings for Turkish Retrieval and NLI: An Empirical Evaluation

> **Built with Bilge** — https://bilge.gov.tr/license · *Bilge ile geliştirilmiştir*
>
> An independent, third-party evaluation of the open-weights `Bilge-embedding-1B` model. It is **not affiliated with, endorsed or certified by TÜBİTAK or TÜBİTAK BİLGEM**. No model weights, third-party dataset text or embedding caches are distributed here — everything is downloaded from the official sources at pinned revisions.

[Türkçe özet → README_TR.md](README_TR.md)

## 1. Motivation
Turkish is an **agglutinative** language: much of "who did what to whom" is carried by suffixes (accusative *-ı/-i*, dative *-a/-e*, ablative *-dan/-den*, passive *-ıl/-in*, negation *-ma/-me*) rather than by word order, and word order is flexible (`Jale Lale'yi beğendi` ≈ `Lale'yi Jale beğendi`, but `Jale'yi Lale beğendi` reverses the roles). Models that tokenise Turkish poorly or rely on bag-of-words overlap can miss such distinctions. Turkish-first embedding models are therefore worth testing on the tasks where embeddings are actually used — **retrieval** and **sentence-pair inference** — against both a lexical baseline and a strong multilingual baseline.

## 2. The model and what is tested
`BILGEM-AI/Bilge-embedding-1B` (revision pinned in `configs/pinned.toml`) is a Turkish-first embedding model: a ≈1B-parameter decoder language model turned into a bidirectional encoder and trained contrastively (2,048-d, mean pooling, L2-normalised; instruction prompts such as `query` and `sts`). It is gated on the Hugging Face Hub and released under the Bilge Community License (Apache-2.0 base + additional terms). **It is an embedding model, not an off-the-shelf NLI classifier**: the NLI numbers below come from a small *trained linear layer on frozen vectors*.
Baselines: BM25 (word and 5-character-prefix tokenisation, a crude Turkish stemmer) and `intfloat/multilingual-e5-small`. A task-trained `mDeBERTa-v3-base-mnli-xnli` classifier is shown only as a *reference* (it was fine-tuned on MNLI/XNLI data, so it is in-distribution on the NLI sets).

## 3. Setup
| Task | Data (not redistributed) | Protocol |
|---|---|---|
| Evidence retrieval | **XQuAD-tr** (human-translated SQuAD dev): 1,171 sentences, 623 test / 564 dev questions (fixed hash split) | rank all sentences per question; gold = the sentence containing the answer; MRR, Recall@k; 95 % paragraph-cluster bootstrap |
| NLI probe | train on **TrGLUE-MNLI** (machine-translated MNLI, 146,643 pairs after cleaning); evaluate on TrMNLI mismatched/matched, and out-of-distribution on **XNLI-tr** test (5,010) / validation (2,490) | features `[u, v, \|u−v\|, u⊙v]` → logistic regression; C chosen on a premise-grouped dev split only; macro-F1, confusion matrices, calibration (ECE), 95 % premise-cluster bootstrap |
| Role reversal (**exploratory; items not distributed**) | 480 automatically constructed minimal-pair units used in the original study — **not included** (authorship/redistribution rights unconfirmed); code accepts your own items | cosine / probe pair accuracy; **not human-validated**; aggregate numbers are reference only |
Hybrid retrieval uses **reciprocal-rank fusion** with equal weights and k = 60, fixed in advance and never tuned.

## 4. Results

### 4.1 Retrieval (XQuAD-tr, sentence level, test half, n = 623)
| System | MRR [95 % CI] | Recall@1 | Recall@5 |
|---|---|---|---|
| BM25 (word) | 0.670 [0.628, 0.710] | 0.591 | 0.759 |
| BM25 prefix5 | **0.787** [0.756, 0.819] | 0.703 | 0.896 |
| mE5-small | **0.816** [0.784, 0.847] | 0.737 | 0.920 |
| **BİLGE-1B** | **0.859** [0.832, 0.885] | 0.788 | 0.953 |
| RRF hybrid (BM25 prefix5 + BİLGE) | **0.838** [0.811, 0.865] | 0.754 | 0.936 |

![retrieval](figures/retrieval_mrr.png)

Paired MRR differences (test): BİLGE − BM25 prefix5 **+0.072** [0.044, 0.100]; BİLGE − mE5 **+0.042** [0.017, 0.068]; RRF hybrid − BİLGE **−0.021** [−0.039, −0.001] — the equal-weight hybrid was *worse* than BİLGE alone (dev: −0.037), and helps only at paragraph level. Full tables for both halves: [`results/tables.md`](results/tables.md).

### 4.2 NLI probe (macro-F1 [95 % CI])
| System | TrMNLI mismatched | TrMNLI matched (clean) | XNLI-tr test |
|---|---|---|---|
| lexical LR | 0.663 | 0.648 | 0.431 |
| BİLGE cosine only | 0.690 | 0.680 | 0.371 |
| mE5 cosine only | 0.603 | 0.590 | 0.348 |
| mE5 + LR | 0.790 [0.782, 0.798] | 0.755 | 0.531 [0.518, 0.544] |
| **BİLGE + LR** | **0.872** [0.865, 0.879] | 0.836 | **0.578** [0.564, 0.590] |
| mDeBERTa, task-trained *(reference; in-distribution)* | 0.838 | 0.793 | 0.807 |

![nli](figures/nli_macro_f1.png)

BİLGE + LR beats mE5 + LR by +0.082 [0.074, 0.091] in distribution and +0.046 [0.032, 0.061] on XNLI-tr test, but **both probes lose ≈ 0.3 macro-F1 out of distribution**, and the cosine alone is near chance on XNLI-tr. Calibration degrades too (BİLGE + LR ECE 0.018 → 0.149). Confusion matrices, false-entailment rates and ECE for every system and set: [`results/tables.md`](results/tables.md).

### 4.3 Role reversal / voice / negation (EXPLORATORY — constructed items, not human-validated)
*Reference result from the original study; **the items are not distributed and this repository cannot re-derive the numbers** unless you supply comparable items (`docs/ROLE_REVERSAL.md`).* On 480 automatically generated minimal-pair units, BİLGE's cosine prefers the role-preserving paraphrase over the role-reversed/negated sentence in 0.550 [0.460, 0.633] of units (mE5: 0.506); using the probe's P(entailment) gives 0.594 [0.529, 0.655] (mE5 0.579; task-trained mDeBERTa 0.719). The probes predict "entailment" for ~80 % of the *negative* sentences. **These items were never validated by native speakers**, many negatives are neutral rather than contradictory by construction, and the numbers are descriptive of this constructed set — they are **not** accuracy against gold labels. See [`docs/ROLE_REVERSAL.md`](docs/ROLE_REVERSAL.md).

## 5. Main findings
1. **As a first-stage Turkish retriever BİLGE-1B was the strongest of the five systems tested** (test MRR 0.859 vs 0.787 BM25-prefix5 and 0.816 mE5-small). It costs ≈ 4 GB of GPU memory and seconds of encoding for the whole collection.
2. **Equal-weight BM25 + BİLGE fusion did not help** (0.838 < 0.859); we do not claim a better hybrid.
3. **Strong embedding similarity does not make a reliable NLI classifier.** A linear probe on frozen BİLGE vectors reaches 0.872 on TrMNLI but 0.578 on XNLI-tr. Follow-up diagnostics (reference numbers, [`docs/GENERALIZATION.md`](docs/GENERALIZATION.md)) attribute most of the drop to dataset difficulty and hypothesis-only shortcuts in the machine-translated training set rather than to regularisation, and the BİLGE > mE5 advantage persists at equal feature dimension.
4. **Role-reversal sensitivity is not demonstrated**: on constructed, unvalidated items (not distributed here) BİLGE is close to chance on cosine pair accuracy; treat this as an exploratory pointer, not a finding.
5. **Retrieval gains have not been shown to improve end-to-end RAG answers.** In a 200-question paired comparison with a frozen 0.6B generator and NLI verifier, answer accuracy moved 0.310 → 0.340 (+0.030, 95 % CI [−0.047, 0.105]); the generator and verifier, not retrieval, were the bottleneck ([`docs/END_TO_END_RAG.md`](docs/END_TO_END_RAG.md)).

## 6. Limitations and contamination caveats
- **BİLGE's training data are undisclosed.** XQuAD/SQuAD, TrGLUE-MNLI, XNLI and SNLI-TR are public; their (or their English sources') presence in BİLGE's or mE5's training data **can be neither confirmed nor excluded** (see [`docs/CONTAMINATION.md`](docs/CONTAMINATION.md)). Results are associations on public benchmarks, not clean out-of-training estimates.
- One small retrieval collection (240 paragraphs, translated SQuAD questions that often share vocabulary with the evidence — favouring lexical systems, yet BİLGE still wins); no noisy or multi-document corpus; no ANN/latency study at scale.
- TrGLUE-MNLI and XNLI-tr are both translations of MNLI-family material: source-level overlap cannot be detected from Turkish strings. The mDeBERTa reference was fine-tuned on MNLI/XNLI data and is not an independent baseline.
- The NLI probe is linear on frozen vectors (no MLP, no fine-tuning); XNLI-tr test had been inspected earlier in the original project.
- Role-reversal items are constructed, unvalidated and **not distributed**; the annotation protocol drafted for them was **not executed**.
- Single seed and split; bf16 inference noise (≈ 1e-3 in vector entries) can flip near-tied ranks.
- Track A (embedding-based diagnostics of shared NLI errors) and the contamination, generalisation and end-to-end analyses were done in a larger private project; their numbers are included as **reference results** only, and their code is **not** part of this repository ([`docs/TRACK_A.md`](docs/TRACK_A.md)).

**Reproduction check.** This repository was implemented independently of the original project's code; running it reproduced the original project's retrieval MRRs (BM25 word/prefix5, mE5-small, BİLGE, RRF hybrid; dev and test halves; identical at three decimals), the NLI macro-F1 values (0.872 / 0.836 / 0.578 …) (the role-reversal accuracies were also reproduced, but that evaluation's items are not distributed). See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## 7. Installation and reproduction
Python 3.12 (3.11+ should work). Windows and Linux paths are handled with `pathlib`; on Windows set `PYTHONUTF8=1`.
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                           # pinned; CUDA 12.6 PyTorch wheels
hf auth login                                             # BİLGE is gated: accept the license at https://huggingface.co/BILGEM-AI/Bilge-embedding-1B first
pytest tests                                              # offline smoke tests (no network/GPU)
python experiments/verify_assets.py                       # revisions + SHA-256 of models and datasets
python experiments/run_retrieval.py                       # results/retrieval_{dev,test}.json   (~5 min, GPU ≥ 4 GB)
python experiments/run_nli.py                             # results/nli_*.json                   (~25 min, GPU ≥ 16 GB)
python experiments/run_role_reversal.py                   # optional, exploratory: needs your own items in data/role_reversal/items.jsonl; run after run_nli.py
python experiments/make_report.py                         # results/tables.md, figures/*.png
```
`python experiments/run_retrieval.py --smoke` runs the whole retrieval pipeline offline on a toy corpus. Never put your Hugging Face token in a file in this repository; `hf auth login` stores it outside.

## 8. Hardware and runtime
Developed and validated on one workstation: NVIDIA RTX 4000 Ada (20 GB), Windows 10, PyTorch 2.14.1+cu126. Measured: retrieval ≈ 5 min total; NLI embedding of 350,993 unique sentences ≈ 11 min (BİLGE, bf16, 6.5 GB VRAM) + 2 min (mE5); BİLGE probe fitting ≈ 5 min with a ≈ 15 GB VRAM peak (full-batch L-BFGS); ≈ 2 GB disk cache. Details and what needs a large GPU: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## 9. Licenses and citations
**This repository's own license:** original source code (`src/`, `experiments/`, `tests/`, `configs/`) — **Apache-2.0** ([`LICENSE`](LICENSE)); original documentation, figures and aggregate result files (`README*.md`, `docs/`, `figures/`, `results/`) — **CC BY 4.0** ([`LICENSE-docs.txt`](LICENSE-docs.txt)); see [`NOTICE`](NOTICE). Copyright 2026 Ayşe Asena DAĞCI. **Third-party materials keep their own licenses** and are not distributed here
- BİLGE-embedding-1B: TÜBİTAK BİLGEM, model card at https://huggingface.co/BILGEM-AI/Bilge-embedding-1B.
- multilingual-e5: Wang et al., *Multilingual E5 Text Embeddings: A Technical Report*, 2024.
- XQuAD: Artetxe, Ruder, Yogatama, *On the Cross-lingual Transferability of Monolingual Representations*, ACL 2020.
- XNLI: Conneau et al., *XNLI: Evaluating Cross-lingual Sentence Representations*, EMNLP 2018. MNLI: Williams et al., NAACL 2018.
- TrGLUE: Altınok, *TrGLUE* (turkish-nlp-suite), https://huggingface.co/datasets/turkish-nlp-suite/TrGLUE.
- mDeBERTa-v3: He et al., *DeBERTaV3*, 2021; model by M. Laurer (MIT).
- Reciprocal rank fusion: Cormack, Clarke, Büttcher, SIGIR 2009. BM25: Robertson & Zaragoza, 2009.

**Development note.** This repository was developed with AI assistance (Anthropic's Claude, recorded as `Co-Authored-By` in the commit history); the author reviewed and takes responsibility for the released content.

Citation metadata for this repository: [`CITATION.cff`](CITATION.cff) (software citation only; there is no associated paper, venue or DOI).
