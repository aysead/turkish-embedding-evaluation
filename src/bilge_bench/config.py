"""Configuration and path handling (no hard-coded machine paths; everything relative to the repository or set via environment)."""
from __future__ import annotations
import hashlib, os, tomllib
from pathlib import Path

ROOT = Path(os.environ.get("BILGE_BENCH_ROOT", Path(__file__).resolve().parents[2]))
CACHE = Path(os.environ.get("BILGE_BENCH_CACHE", ROOT / "cache"))      # raw data, embeddings, probe weights (git-ignored)
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def load_toml(name: str) -> dict:
    with open(ROOT / "configs" / name, "rb") as f:
        return tomllib.load(f)


def pinned() -> dict:
    return load_toml("pinned.toml")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
