# Reproducibility, hardware and what needs what

| Experiment | Command | Needs | Measured (RTX 4000 Ada 20 GB, Windows 10) |
|---|---|---|---|
| Offline smoke tests | `pytest tests` | CPU only, no network | seconds |
| Result tables/figures | `python experiments/make_report.py` | CPU only; reads `results/*.json` | seconds |
| Asset verification | `python experiments/verify_assets.py` | network; `hf auth login` + accepted license for the gated BİLGE repo | < 2 min |
| Retrieval (XQuAD-tr) | `python experiments/run_retrieval.py` | GPU recommended (≈ 4 GB VRAM), BİLGE access | BİLGE load ≈ 8–18 s; encoding ≈ 6 s per half; whole run ≈ 3–5 min including model loading |
| NLI probes | `python experiments/run_nli.py` | **GPU with ≥ 16 GB VRAM** for the full-batch L-BFGS BİLGE probe (8,192 features × 146,643 pairs); ≈ 2 GB disk cache (embeddings of 350,993 unique texts, fp16) | embedding BİLGE ≈ 11 min (≈ 6.5 GB VRAM), mE5 ≈ 2 min, probe fitting ≈ 5 min (≈ 15 GB peak), reference ≈ 20 s |
| Role-reversal (exploratory) | `python experiments/run_role_reversal.py` | **user-supplied items** (not distributed); after the NLI step; GPU recommended | ≈ 1 min |
Not reproducible here (documented as reference numbers only): contamination checks, NLI generalisation diagnostics, Track A diagnostics, the end-to-end RAG comparison — their code depends on the original project.
**Pins.** All Hub revisions are commit hashes; downloaded dataset files are SHA-256 verified on every load; the BİLGE weights/modeling-code hashes are recorded and checkable with `verify_assets.py`.
**Determinism.** Seeds are fixed; BM25/RRF are deterministic. BİLGE runs in bf16: vector entries differ at ≈ 1e-3 between batch sizes/devices, which can flip ties and near-tied ranks; expect third-decimal differences in some metrics (see "Determinism check" in the README). L-BFGS on GPU is not bit-reproducible.
**Windows and Linux.** Paths use `pathlib`; files are UTF-8 with LF line endings (`.gitattributes`); on Windows set `PYTHONUTF8=1`. Linux was not available for validation here — please report problems.
**CPU-only.** Not validated for BİLGE-1B at scale (bf16 matmuls on CPU are slow); retrieval on a CPU is expected to take tens of minutes, the NLI embedding step many hours.
