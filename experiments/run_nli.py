"""python experiments/run_nli.py [--steps embed,probe,reference,analyze]   (default: all). Writes results/nli_*.json; embeddings/probs go to the git-ignored cache."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bilge_bench import nli
from bilge_bench.config import load_toml
from bilge_bench.data import prepare_nli

ap = argparse.ArgumentParser(); ap.add_argument("--steps", default="embed,probe,reference,analyze"); ap.add_argument("--device", default=None); a = ap.parse_args(); steps = a.steps.split(",")
cfg = load_toml("nli.toml"); prep = prepare_nli(cfg["seed"], cfg["dev_modulus"]); print(prep["info"])
if "embed" in steps: print(nli.embed_all(prep, cfg, a.device))
if "probe" in steps: nli.run_probes(prep, cfg, a.device)
if "reference" in steps: print(nli.run_reference(prep, cfg))
if "analyze" in steps: nli.analyze(prep, cfg)
