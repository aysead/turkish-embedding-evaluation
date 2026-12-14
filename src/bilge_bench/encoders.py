"""Frozen encoders (never fine-tuned). BİLGE-embedding-1B and multilingual-e5-small through sentence-transformers at pinned Hub revisions."""
from __future__ import annotations
import numpy as np
from .config import pinned


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


class _Base:
    def _encode(self, texts, batch, **kw) -> np.ndarray:
        import torch
        while True:
            try:
                return np.asarray(self.m.encode(list(texts), batch_size=batch, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, **kw), np.float32)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); batch //= 2
                if batch < 1:
                    raise

    def close(self):
        import torch
        del self.m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class Bilge(_Base):
    """bf16 on GPU, mean pooling + L2 norm (model config). Requires accepting the Bilge Community License on the Hub and `hf auth login`.
    `trust_remote_code=True` executes the model's pinned modeling file (sha256 recorded in configs/pinned.toml)."""
    def __init__(self, dtype: str = "bfloat16", batch_size: int = 32, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer
        c = pinned()["models"]["bilge"]; self.batch = batch_size
        self.m = SentenceTransformer(c["repo"], revision=c["revision"], trust_remote_code=True, device=device or _device(), model_kwargs={"dtype": getattr(torch, dtype)})

    def queries(self, texts, prompt="query"):
        return self._encode(texts, self.batch, prompt_name=prompt)

    def documents(self, texts):
        return self._encode(texts, self.batch)                      # no prompt for documents

    def sts(self, texts, prompt="sts"):
        return self._encode(texts, self.batch, prompt_name=prompt)  # symmetric pair tasks: same prompt on both sides


class E5(_Base):
    def __init__(self, dtype: str = "float32", batch_size: int = 64, max_seq_length: int = 512, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer
        c = pinned()["models"]["e5"]; self.batch = batch_size
        self.m = SentenceTransformer(c["repo"], revision=c["revision"], device=device or _device(), model_kwargs={"dtype": getattr(torch, dtype)})
        self.m.max_seq_length = max_seq_length

    def encode(self, texts, prefix: str):
        return self._encode([prefix + t for t in texts], self.batch)
