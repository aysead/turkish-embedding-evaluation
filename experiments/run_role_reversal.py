"""python experiments/run_role_reversal.py [--no-probes] [--no-reference]   -> results/role_reversal_exploratory.json
EXPLORATORY: needs USER-SUPPLIED items (JSONL with query/positive/negative; default data/role_reversal/items.jsonl, git-ignored).
The items of the original exploratory study are not distributed. Probe scoring needs `run_nli.py --steps embed,probe` first."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bilge_bench import roles

ap = argparse.ArgumentParser(); ap.add_argument("--no-probes", action="store_true"); ap.add_argument("--no-reference", action="store_true"); a = ap.parse_args()
try:
    r = roles.run(with_probes=not a.no_probes, with_reference=not a.no_reference)
except FileNotFoundError as e:
    sys.exit(str(e))
print(json.dumps({k: {m: v.get(m) for m in ("pair_accuracy_cosine", "pair_accuracy_P_entail")} for k, v in r["systems"].items()}, indent=1))
