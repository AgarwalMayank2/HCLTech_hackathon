"""BM25 term weights for named Qdrant sparse vectors. No model download or vocabulary file."""
from __future__ import annotations

import hashlib
import re
from collections import Counter

from qdrant_client import models

from .embeddings import _STOP

# The same reference length is used on every upload, so adding a policy does not
# require re-encoding earlier documents. Qdrant computes live collection IDF.
K1, B, REFERENCE_LENGTH = 1.2, 0.75, 100
_TERM = re.compile(r"[^\W_]+(?:[.-][^\W_]+)*", re.UNICODE)


def sparse_vector(text: str, *, query: bool = False) -> models.SparseVector:
    terms = [t for t in _TERM.findall(text.casefold()) if t not in _STOP]
    # Fold ordinary English plurals, preserving dotted and hyphenated identifiers and words such as "class".
    terms = [t[:-1] if t.isalpha() and len(t) > 4 and t.endswith("s")
             and not t.endswith(("ss", "is", "us")) else t for t in terms]
    # A whole dotted clause or hyphenated identifier is one searchable term.
    counts = Counter(int.from_bytes(hashlib.blake2s(t.encode(), digest_size=4).digest(), "big") for t in terms)
    indices = sorted(counts)
    norm = K1 * (1 - B + B * len(terms) / REFERENCE_LENGTH)
    values = [1.0 if query else (K1 + 1) * counts[i] / (counts[i] + norm) for i in indices]
    return models.SparseVector(indices=indices, values=values)


def sparse_document(payload: dict) -> models.SparseVector:
    ids = " ".join(payload.get("clause_ids") or [])
    # A long regulatory subject repeated on every chunk makes unrelated sections
    # match the same keywords. Keep the full title in the dense input and payload.
    title = payload["title"] if len(payload["title"].split()) <= 12 else ""
    return sparse_vector(f"{title} {payload.get('section_path', '')} {ids} {payload['text']}")
