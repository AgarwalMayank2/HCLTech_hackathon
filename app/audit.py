"""FR-08 audit trail + feedback: every question, the passages retrieved, the answer, citations and reviewer feedback."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from .config import settings
from .store import db, vector_store

_PASSAGE_KEYS = ("label", "chunk_id", "doc_id", "title", "version_label", "version_tag", "location", "score", "text",
                 "dense_rank", "sparse_rank", "fusion_score")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _passage(p: dict) -> dict:
    return {k: p.get(k) for k in _PASSAGE_KEYS}


def log_query(*, kind: str, question: str, status: str, answer: str, citations: list, retrieved: list,
              version_notes: list, flags: dict, models: dict, latency_ms: int, parent_query_id: str | None = None) -> str:
    qid = "q_" + uuid.uuid4().hex[:12]
    cfg = {"top_k": settings.top_k, "max_sources": settings.max_sources, "min_relevance": settings.min_relevance,
           "relative_cutoff": settings.relative_cutoff, "min_claim_support": settings.min_claim_support,
           "collection": vector_store().collection, "retrieval": "dense+bm25-rrf"}
    with db() as c:
        c.execute(
            "INSERT INTO queries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (qid, now(), kind, question, parent_query_id, status, answer,
             json.dumps([_passage(x) for x in citations]), json.dumps([_passage(x) for x in retrieved]),
             json.dumps(version_notes), json.dumps(flags), json.dumps(models), json.dumps(cfg), latency_ms),
        )
    return qid


def _q(r) -> dict:
    d = dict(r)
    for k in ("citations", "retrieved", "version_notes", "flags", "models", "config"):
        d[k] = json.loads(d[k]) if d[k] else None
    return d


def get_query(qid: str) -> dict | None:
    with db() as c:
        r = c.execute("SELECT * FROM queries WHERE query_id=?", (qid,)).fetchone()
        fb = c.execute("SELECT * FROM feedback WHERE query_id=? ORDER BY ts", (qid,)).fetchall()
    if not r:
        return None
    d = _q(r)
    d["feedback"] = [dict(f) for f in fb]
    return d


def list_queries(limit: int = 100) -> list[dict]:
    with db() as c:
        rows = c.execute("SELECT * FROM queries ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        fb = c.execute("SELECT * FROM feedback ORDER BY ts").fetchall()
    by_q: dict[str, list] = {}
    for f in fb:
        by_q.setdefault(f["query_id"], []).append(dict(f))
    out = []
    for r in rows:
        d = _q(r)
        d["feedback"] = by_q.get(d["query_id"], [])
        out.append(d)
    return out


def add_feedback(query_id: str, rating: str, comment: str | None, clarification: str | None,
                 followup_query_id: str | None = None) -> str:
    fid = "f_" + uuid.uuid4().hex[:12]
    with db() as c:
        c.execute("INSERT INTO feedback VALUES (?,?,?,?,?,?,?)",
                  (fid, query_id, now(), rating, comment, clarification, followup_query_id))
    return fid


def stats() -> dict:
    with db() as c:
        rows = c.execute("SELECT rating, COUNT(*) n FROM feedback GROUP BY rating").fetchall()
        statuses = c.execute("SELECT status, COUNT(*) n FROM queries GROUP BY status").fetchall()
    return {"feedback": {r["rating"]: r["n"] for r in rows}, "query_status": {r["status"]: r["n"] for r in statuses}}
