## Retrieval

**test half (n = 623 questions; sentence-level evidence retrieval over 1,171 sentences)**

| System | MRR [95% CI] | Recall@1 | Recall@5 | Paragraph MRR |
|---|---|---|---|---|
| BM25 (word) | 0.670 [0.628, 0.710] | 0.591 | 0.759 | 0.859 |
| BM25 prefix5 | 0.787 [0.756, 0.819] | 0.703 | 0.896 | 0.942 |
| mE5-small | 0.816 [0.784, 0.847] | 0.737 | 0.920 | 0.924 |
| BİLGE-1B | 0.859 [0.832, 0.885] | 0.788 | 0.953 | 0.931 |
| RRF(BM25 prefix5 + BİLGE) | 0.838 [0.811, 0.865] | 0.754 | 0.936 | 0.959 |
| RRF(BM25 prefix5 + mE5) | 0.828 [0.798, 0.858] | 0.748 | 0.939 | 0.964 |

Paired MRR differences (95% paragraph-cluster bootstrap):

- bilge 1b - bm25 prefix5: 0.072 [0.044, 0.100]
- bilge 1b - e5 small: 0.042 [0.017, 0.068]
- e5 small - bm25 prefix5: 0.030 [0.007, 0.053]
- rrf bm25p5 bilge - bm25 prefix5: 0.051 [0.036, 0.067]
- rrf bm25p5 bilge - bilge 1b: -0.021 [-0.039, -0.001]
- rrf bm25p5 bilge - rrf bm25p5 e5: 0.010 [-0.003, 0.024]
- bm25 prefix5 - bm25 word: 0.117 [0.089, 0.144]

**dev half (n = 564 questions; sentence-level evidence retrieval over 1,171 sentences)**

| System | MRR [95% CI] | Recall@1 | Recall@5 | Paragraph MRR |
|---|---|---|---|---|
| BM25 (word) | 0.628 [0.586, 0.670] | 0.557 | 0.713 | 0.825 |
| BM25 prefix5 | 0.743 [0.703, 0.781] | 0.658 | 0.853 | 0.924 |
| mE5-small | 0.800 [0.769, 0.831] | 0.711 | 0.920 | 0.936 |
| BİLGE-1B | 0.861 [0.833, 0.888] | 0.793 | 0.950 | 0.938 |
| RRF(BM25 prefix5 + BİLGE) | 0.824 [0.789, 0.858] | 0.754 | 0.908 | 0.950 |
| RRF(BM25 prefix5 + mE5) | 0.801 [0.765, 0.835] | 0.718 | 0.901 | 0.943 |

Paired MRR differences (95% paragraph-cluster bootstrap):

- bilge 1b - bm25 prefix5: 0.118 [0.089, 0.151]
- bilge 1b - e5 small: 0.061 [0.037, 0.084]
- e5 small - bm25 prefix5: 0.058 [0.029, 0.088]
- rrf bm25p5 bilge - bm25 prefix5: 0.082 [0.065, 0.099]
- rrf bm25p5 bilge - bilge 1b: -0.037 [-0.061, -0.015]
- rrf bm25p5 bilge - rrf bm25p5 e5: 0.023 [0.008, 0.039]
- bm25 prefix5 - bm25 word: 0.115 [0.087, 0.144]


## NLI probes

Macro-F1 [95% premise-cluster CI]

| System | TrMNLI mismatched | TrMNLI matched (clean) | XNLI-tr test | XNLI-tr validation |
|---|---|---|---|---|
| lexical LR | 0.663 [0.653, 0.672] | 0.648 [0.638, 0.659] | 0.431 [0.418, 0.443] | 0.430 [0.411, 0.447] |
| BİLGE cosine | 0.690 [0.681, 0.699] | 0.680 [0.671, 0.689] | 0.371 [0.358, 0.383] | 0.380 [0.362, 0.399] |
| mE5 cosine | 0.603 [0.594, 0.613] | 0.590 [0.580, 0.600] | 0.348 [0.336, 0.360] | 0.341 [0.324, 0.357] |
| mE5 + LR | 0.790 [0.782, 0.798] | 0.755 [0.746, 0.763] | 0.531 [0.518, 0.544] | 0.521 [0.502, 0.539] |
| BİLGE + LR | 0.872 [0.865, 0.879] | 0.836 [0.828, 0.844] | 0.578 [0.564, 0.590] | 0.604 [0.586, 0.621] |
| mDeBERTa (task-trained, reference) | 0.838 [0.830, 0.846] | 0.793 [0.785, 0.802] | 0.807 [0.796, 0.817] | n/a (fine-tuned on this split) |

BİLGE+LR minus mE5+LR (paired): TrMNLI mismatched 0.082 [0.074, 0.091]; TrMNLI matched (clean) 0.081 [0.073, 0.090]; XNLI-tr test 0.046 [0.032, 0.061]; XNLI-tr validation 0.083 [0.062, 0.103]

False-entailment rate (gold neutral/contradiction predicted entailment) and ECE (15 bins):

| System | TrMNLI mismatched FER / ECE | TrMNLI matched (clean) FER / ECE | XNLI-tr test FER / ECE | XNLI-tr validation FER / ECE |
|---|---|---|---|---|
| lexical LR | 0.241 / 0.029 | 0.261 / 0.018 | 0.180 / 0.164 | 0.185 / 0.170 |
| BİLGE cosine | 0.092 / 0.065 | 0.152 / 0.050 | 0.048 / 0.194 | 0.056 / 0.189 |
| mE5 cosine | 0.233 / 0.037 | 0.255 / 0.023 | 0.047 / 0.179 | 0.042 / 0.184 |
| mE5 + LR | 0.145 / 0.023 | 0.183 / 0.012 | 0.146 / 0.138 | 0.138 / 0.152 |
| BİLGE + LR | 0.080 / 0.018 | 0.125 / 0.019 | 0.133 / 0.149 | 0.118 / 0.131 |
| mDeBERTa (task-trained, reference) | 0.113 / 0.136 | 0.166 / 0.178 | 0.100 / 0.163 | n/a |

Confusion matrices (rows gold, columns predicted: entailment, neutral, contradiction):

- TrMNLI mismatched, BİLGE + LR: [[2724, 169, 179], [245, 2643, 191], [245, 149, 2655]]
- TrMNLI mismatched, mE5 + LR: [[2418, 205, 449], [255, 2593, 231], [631, 168, 2250]]
- TrMNLI matched (clean), BİLGE + LR: [[2496, 112, 245], [345, 2375, 203], [377, 137, 2335]]
- TrMNLI matched (clean), mE5 + LR: [[2167, 182, 504], [362, 2352, 209], [693, 174, 1982]]
- XNLI-tr test, BİLGE + LR: [[932, 350, 388], [342, 805, 523], [102, 403, 1165]]
- XNLI-tr test, mE5 + LR: [[734, 448, 488], [306, 1001, 363], [180, 555, 935]]
- XNLI-tr validation, BİLGE + LR: [[481, 175, 174], [149, 450, 231], [47, 212, 571]]
- XNLI-tr validation, mE5 + LR: [[363, 220, 247], [149, 481, 200], [80, 296, 454]]


## Role reversal (exploratory)

EXPLORATORY - constructed, not human-validated (n = 480 units; items not distributed, numbers cannot be re-derived from this repository unless you supply comparable items)

| System | Pair accuracy (cosine) | Pair accuracy (P(entail)) | Negatives predicted entailment |
|---|---|---|---|
| BİLGE-1B (cosine / probe) | 0.550 [0.460, 0.633] | 0.594 [0.529, 0.655] | 0.819 |
| mE5-small (cosine / probe) | 0.506 [0.439, 0.582] | 0.579 [0.519, 0.640] | 0.785 |
| mDeBERTa (task-trained, reference) | - | 0.719 [0.651, 0.782] | 0.758 |
