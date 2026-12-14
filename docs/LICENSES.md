# Licenses, attribution and redistribution status

**This repository redistributes no third-party model weights, no raw third-party dataset text and no embedding caches.** Datasets and models are downloaded by the
user from their official sources at pinned revisions (`configs/pinned.toml`) and must be used under their own terms.

## Required BİLGE attribution
> **Built with Bilge** — https://bilge.gov.tr/license  ·  *(Bilge ile geliştirilmiştir)*

This repository is an **independent third-party evaluation**. It is not affiliated with, endorsed, sponsored, certified or validated by TÜBİTAK or TÜBİTAK BİLGEM, and nothing
here is an official statement of either. Results describe one embedding checkpoint on specific benchmarks.
BİLGE-embedding-1B is licensed under the *TÜBİTAK Bilge Community License Agreement 1.0* (identifier `bilge-community-1.0`: Apache-2.0 base terms plus additional terms on naming,
attribution, no endorsement, trademark, ownership and acceptable use). The model is gated on the Hub: each user must accept the license there. The license reserves the name
"Bilge" and the prefix "Bilge-" for official releases (it concerns *model* names; this repository is therefore named `turkish-embedding-evaluation` without the "Bilge" prefix, and it states its independent, non-affiliated status prominently). No BİLGE weights, derived models or vectors are distributed here.

## Assets used
| Asset | Pinned revision | License (as stated by the source) | Used for | Redistributed here? |
|---|---|---|---|---|
| BİLGE-embedding-1B (`BILGEM-AI/Bilge-embedding-1B`) | `fe3d333f…` (full hash in `configs/pinned.toml`) | bilge-community-1.0 (gated) | encoder under test | **No** |
| multilingual-e5-small (`intfloat/multilingual-e5-small`) | `614241f6…` | MIT | baseline encoder | No |
| mDeBERTa-v3-base-mnli-xnli (`MoritzLaurer/…`) | `8adb042d…` | MIT | optional task-trained reference | No |
| XQuAD-tr (`google/xquad`, `xquad.tr`) | `51adfef1…` | CC BY-SA 4.0 | retrieval benchmark | **No** (download script + SHA-256) |
| TrGLUE-MNLI (`turkish-nlp-suite/TrGLUE`, `mnli`) | `c3f11352…` | CC BY-SA 4.0 (dataset card) | NLI training / TrMNLI evaluation | **No** |
| XNLI-tr (`facebook/xnli`, `tr`) | `b8dd5d7a…` | The Hub card has no license field; the official XNLI repository ships **CC BY-NC 4.0** (NonCommercial) | out-of-distribution NLI evaluation | **No** — non-commercial terms apply to anyone who downloads it |
| Role-reversal items (original study) | n/a | Authorship and redistribution rights **unconfirmed** | exploratory evaluation | **No** — excluded; only aggregate metrics are kept (`results/reference/`) |

Share-alike note: CC BY-SA datasets are not redistributed, so no share-alike obligation attaches to this repository's code or aggregate numbers. Aggregate metrics and per-system
statistics in `results/` are the authors' own computations and contain no dataset text (only counts, scores, confusion matrices).

## Python dependencies (installed by the user, not vendored)
torch (BSD-style), transformers (Apache-2.0), sentence-transformers (Apache-2.0), huggingface_hub (Apache-2.0), tokenizers (Apache-2.0), safetensors (Apache-2.0),
sentencepiece (Apache-2.0), protobuf (BSD-3-Clause), numpy (BSD-3-Clause), pandas (BSD-3-Clause), pyarrow (Apache-2.0), matplotlib (PSF-style matplotlib license), pytest (MIT).
`trust_remote_code=True` is required by the BİLGE checkpoint; the executed modeling file is pinned and its SHA-256 recorded (`modeling_code_sha256`).

## This repository's own license (scope separation)
| Material | License | File |
|---|---|---|
| Original source code: `src/`, `experiments/`, `tests/`, `configs/`, `requirements.txt` | Apache License 2.0 | `LICENSE` |
| Original documentation, figures, aggregate result files: `README*.md`, `docs/`, `figures/`, `results/`, `CITATION.cff` | CC BY 4.0 | `LICENSE-docs.txt` |
| Third-party models and datasets (listed above) | their own licenses — not distributed, not covered by either license above | — |
Copyright 2026 Ayşe Asena DAĞCI, who confirmed the right to release this independently developed work. Parts of the code and text were produced with AI-assistant help (Claude); the commit trailer records this.
The numeric reference results in `results/reference/` summarise analyses from the author's earlier private research project; they contain only aggregate numbers.
