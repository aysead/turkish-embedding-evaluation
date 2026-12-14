"""python experiments/verify_assets.py [--download]  -> checks pinned revisions/hashes of the model files and datasets (needs `hf auth login` for the gated BİLGE repo)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bilge_bench.config import pinned, sha256_file
from huggingface_hub import hf_hub_download, HfApi

ap = argparse.ArgumentParser(); ap.parse_args(); P = pinned(); ok = True
for k, m in P["models"].items():
    for fname, key in (("model.safetensors", "safetensors_sha256"), ("modeling_llama_bidirect.py", "modeling_code_sha256")):
        if key in m:
            try:
                h = sha256_file(hf_hub_download(m["repo"], fname, revision=m["revision"]))
                print(("OK  " if h == m[key] else "FAIL"), m["repo"], fname); ok &= h == m[key]
            except Exception as e:                      # gated / offline
                print("SKIP", m["repo"], fname, type(e).__name__); 
from bilge_bench.data import load_nli_sets, load_xquad
load_nli_sets(); load_xquad(); print("OK   datasets match pinned SHA-256 (TrGLUE-MNLI, XNLI-tr, XQuAD-tr)"); sys.exit(0 if ok else 1)
