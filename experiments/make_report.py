"""python experiments/make_report.py   -> results/tables.md and figures/*.png from the result JSON files (no model, no download)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bilge_bench import report

report.write_all(); print("wrote results/tables.md and figures/")
