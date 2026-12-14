"""python experiments/run_retrieval.py [--part dev|test|both] [--smoke]   -> results/retrieval_<part>.json"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bilge_bench import retrieval

ap = argparse.ArgumentParser(); ap.add_argument("--part", default="both", choices=["dev", "test", "both"]); ap.add_argument("--smoke", action="store_true", help="offline synthetic corpus + hashing encoder; no downloads, no GPU")
a = ap.parse_args()
if a.smoke:
    r = retrieval.run("test", smoke=True); print({k: round(v["mrr"]["est"], 3) for k, v in r["systems"].items()}); sys.exit(0)
for part in (["dev", "test"] if a.part == "both" else [a.part]):
    r = retrieval.run(part); print(part, {k: round(v["mrr"]["est"], 3) for k, v in r["systems"].items()})
