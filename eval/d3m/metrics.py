"""Shared helpers and metric functions for the D3M evaluation (pure Python, no app imports).

Relevance is defined by gold *quotes*, not by section ids: a chunk is relevant to an evidence item when the chunk's
normalised text contains the item's normalised quote. That way the labels stay valid whatever the chunker does,
and different chunking settings can be compared on the same gold data.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = HERE / "dataset.json"
ABSTAIN_STATUSES = {"insufficient_evidence", "needs_clarification"}


# --------------------------------------------------------------------------- data
def load_dataset(path: Path | str = DATASET) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def norm(s: str) -> str:
    """Lower-case; every non-alphanumeric character (punctuation, %, ½, hyphens, quotes) becomes a space."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).split())


def contains(text: str, quote: str) -> bool:
    q = norm(quote)
    return bool(q) and f" {q} " in f" {norm(text)} "


# --------------------------------------------------------------------------- chunk relevance
def chunk_gain(chunk_text: str, evidence: list[dict]) -> int:
    """Graded relevance of one chunk: the highest grade among the evidence quotes it contains (0 = irrelevant)."""
    return max((e.get("grade", 1) for e in evidence if contains(chunk_text, e["quote"])), default=0)


def covered_evidence(chunk_texts: list[str], evidence: list[dict]) -> list[int]:
    """Indices of evidence items found in at least one of the chunks."""
    return [i for i, e in enumerate(evidence) if any(contains(t, e["quote"]) for t in chunk_texts)]


def retrieval_metrics(ranked_texts: list[str], evidence: list[dict], ks: list[int]) -> dict:
    """Ranked-retrieval metrics for one query.

    hit@k        any chunk in the top k contains a primary (grade 2) quote
    recall@k     share of evidence items whose quote is in the top k            (primary metric: the LLM sees top-k)
    full@k       1 if every primary evidence item is in the top k (all facts needed for the answer were retrieved)
    precision@k  relevant chunks in the top k / k
    ndcg@k       graded (grade 2 / 1) normalised DCG; the ideal ranking is computed from the gains of all chunks
    rr           reciprocal rank of the first relevant chunk (MRR when averaged)
    """
    gains = [chunk_gain(t, evidence) for t in ranked_texts]
    primary = [i for i, e in enumerate(evidence) if e.get("grade", 1) >= 2] or list(range(len(evidence)))
    first = next((i for i, g in enumerate(gains) if g > 0), None)
    out: dict = {"rr": 1.0 / (first + 1) if first is not None else 0.0, "first_relevant_rank": (first + 1) if first is not None else None}
    for k in ks:
        top = ranked_texts[:k]
        cov = set(covered_evidence(top, evidence))
        dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))
        ideal = sorted(gains, reverse=True)[:k]
        idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
        out[f"hit@{k}"] = float(any(i in cov for i in primary))
        out[f"recall@{k}"] = len(cov) / len(evidence)
        out[f"full@{k}"] = float(all(i in cov for i in primary))
        out[f"precision@{k}"] = sum(1 for g in gains[:k] if g > 0) / k
        out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    # R-precision: precision at R = number of chunks that are relevant at all (in the whole ranking)
    r = sum(1 for g in gains if g > 0)
    out["r_precision"] = (sum(1 for g in gains[:r] if g > 0) / r) if r else 0.0
    return out


def mean_dicts(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and not isinstance(rows[0][k], bool)] if rows else []
    return {k: round(statistics.mean(r[k] for r in rows if r.get(k) is not None), 4) for k in keys
            if any(r.get(k) is not None for r in rows)}


# --------------------------------------------------------------------------- answer quality
_NUM = re.compile(r"\d+(?:[.,:/-]\d+)*")


def numbers(text: str) -> set[str]:
    """Numbers as written plus their components ('10,000' -> {'10000', '10', '000'}), as in app/pipeline.py."""
    out = set()
    for n in _NUM.findall(text or ""):
        out.add(n.replace(",", ""))
        out.update(x for x in re.split(r"[.,:/-]", n) if x)
    return out


def fact_recall(answer: str, groups: list[list[str]]) -> tuple[float, list[list[str]]]:
    """Share of required-fact groups satisfied (a group is satisfied when any alternative occurs in the answer)."""
    if not groups:
        return 1.0, []
    low = (answer or "").lower()
    missing = [g for g in groups if not any(alt.lower() in low for alt in g)]
    return 1 - len(missing) / len(groups), missing


def token_f1(pred: str, ref: str) -> float:
    """SQuAD-style token F1 between the answer and the reference answer (a cheap lexical similarity signal)."""
    p, r = norm(pred).split(), norm(ref).split()
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def auroc(pos: list[float], neg: list[float]) -> float | None:
    """Probability that a random positive scores higher than a random negative (ties count 1/2)."""
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else 0.0
    return {"precision": p if p is None else round(p, 4), "recall": r if r is None else round(r, 4), "f1": round(f, 4)}


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def fmt(v, nd: int = 3) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)
