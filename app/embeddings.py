"""Embeddings: Qwen3-Embedding-0.6B (sentence-transformers in-process, or an OpenAI-compatible server) or a
deterministic hashing stand-in for offline tests."""
from __future__ import annotations

import hashlib
import math
import re

import httpx

from .config import auth_headers, settings

# Qwen3-Embedding is instruction-aware: queries get a task instruction, documents are embedded as-is.
QUERY_INSTRUCTION = "Given a question about company policies, procedures or guidelines, retrieve the policy passages that answer it"

_STOP = set(
    "a an the of to in on for and or is are was were be been by with at as from that this these those it its "
    "what when where which who whom how do does did can could should would will shall may might must i we you "
    "our your their there any all".split()
)


class _STEmbedder:
    """Qwen3-Embedding-0.6B in-process via sentence-transformers (CPU by default)."""

    def __init__(self):
        import torch
        from sentence_transformers import SentenceTransformer

        # Recent transformers load Qwen3-Embedding in its bfloat16 checkpoint dtype. Most CPUs have no bf16 hardware
        # (it is emulated), so on CPU force float32: measured 3.4x faster indexing and 2.3x faster queries on an
        # i5-13420H, with vectors at cosine 0.9999 to the bf16 ones.
        kwargs = {"model_kwargs": {"dtype": torch.float32}} if settings.embed_device == "cpu" else {}
        self.model = SentenceTransformer(settings.embed_model, device=settings.embed_device, **kwargs)
        self.model.max_seq_length = 1024  # chunks are <= ~250 tokens; bounds memory on CPU
        self.dim = self.model.get_sentence_embedding_dimension()
        self.name = f"sentence-transformers:{settings.embed_model}@{settings.embed_device}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, batch_size=8, normalize_embeddings=True).tolist()

    def embed_query(self, q: str) -> list[float]:
        return self.model.encode([q], prompt=f"Instruct: {QUERY_INSTRUCTION}\nQuery: ", normalize_embeddings=True)[0].tolist()


class _OpenAIEmbedder:
    """Any OpenAI-compatible /v1/embeddings server (e.g. `vllm serve Qwen/Qwen3-Embedding-0.6B` on a bigger GPU)."""

    def __init__(self):
        self._client = httpx.Client(base_url=settings.embed_url, timeout=120,
                                    headers=auth_headers(settings.embed_api_key))
        self.name = f"openai-compatible:{settings.embed_model}@{settings.embed_url}"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 16):
            r = self._client.post("/v1/embeddings", json={"model": settings.embed_model, "input": texts[i : i + 16]})
            r.raise_for_status()
            out.extend(d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"]))
        return out

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, q):
        return self._embed([f"Instruct: {QUERY_INSTRUCTION}\nQuery: {q}"])[0]


def tokens(text: str) -> list[str]:
    toks = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]
    return [t[:-1] if len(t) > 4 and t.endswith("s") else t for t in toks]


class _HashEmbedder:
    """Offline stand-in: signed feature hashing of unigrams + bigrams. Only for tests / no-GPU demos."""

    dim = 1024
    name = "hash-bow-1024"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        toks = tokens(text)
        feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:8], "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, q):
        return self._vec(q)


_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = {"hash": _HashEmbedder, "openai": _OpenAIEmbedder}.get(settings.embed_backend, _STEmbedder)()
    return _embedder
