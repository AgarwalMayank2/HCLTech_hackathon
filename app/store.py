"""Persistence: SQLite (document registry, audit log, feedback) + Qdrant (chunk vectors and payloads)."""
from __future__ import annotations

import json
import math
import re
from types import SimpleNamespace
import sqlite3
import threading
import uuid
from contextlib import contextmanager

from qdrant_client import QdrantClient, models

from .config import settings
from .lexical import sparse_document, sparse_vector

_db_lock = threading.RLock()
_q_lock = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    family TEXT NOT NULL,
    title TEXT NOT NULL,
    version TEXT,
    effective_date TEXT,
    status TEXT NOT NULL,
    owner TEXT,
    classification TEXT NOT NULL,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    file_type TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    page_count INTEGER,
    num_chunks INTEGER NOT NULL,
    ingest_seq INTEGER NOT NULL,
    ingested_at TEXT NOT NULL,
    metadata_sources TEXT,
    version_status TEXT NOT NULL DEFAULT 'unknown',
    is_current INTEGER NOT NULL DEFAULT 0,
    superseded_by TEXT
);
CREATE INDEX IF NOT EXISTS idx_documents_family ON documents(family);
CREATE TABLE IF NOT EXISTS queries (
    query_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    question TEXT NOT NULL,
    parent_query_id TEXT,
    status TEXT NOT NULL,
    answer TEXT,
    citations TEXT,
    retrieved TEXT,
    version_notes TEXT,
    flags TEXT,
    models TEXT,
    config TEXT,
    latency_ms INTEGER
);
CREATE TABLE IF NOT EXISTS feedback (
    feedback_id TEXT PRIMARY KEY,
    query_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    rating TEXT NOT NULL,
    comment TEXT,
    clarification TEXT,
    followup_query_id TEXT
);
"""


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(settings.sqlite_path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


_con = _connect()
_con.executescript(SCHEMA)
_con.commit()


@contextmanager
def db():
    with _db_lock:
        try:
            yield _con
            _con.commit()
        except Exception:
            _con.rollback()
            raise


def row_to_doc(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["metadata_sources"] = json.loads(d["metadata_sources"] or "{}")
    d["is_current"] = bool(d["is_current"])
    return d


def get_doc(doc_id: str) -> dict | None:
    with db() as c:
        r = c.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
    return row_to_doc(r) if r else None


def list_docs(family: str | None = None) -> list[dict]:
    with db() as c:
        if family:
            rows = c.execute("SELECT * FROM documents WHERE family=? ORDER BY ingest_seq", (family,)).fetchall()
        else:
            rows = c.execute("SELECT * FROM documents ORDER BY family, ingest_seq").fetchall()
    return [row_to_doc(r) for r in rows]


# --------------------------------------------------------------------------- Qdrant
def cosine(a, b) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb) if na and nb else 0.0


def chunk_id(doc_id: str, index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}/{index}"))


def _doc_filter(doc_id):
    return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])


_HISTORY = re.compile(r"\b(?:v(?:ersion)?\s*\d+|rev(?:ision)?\.?\s*\d+|draft|older|old|prior|"
                      r"previous|retired|superseded|historical|compare|changed?|versus|vs|20\d\d)\b", re.I)


def _prefer_current(hits, question):
    """Only break near ties within the same policy section. Keep historical questions in retrieval order."""
    if not question or _HISTORY.search(question):
        return
    for i, h in enumerate(hits):
        p = h.payload
        if p.get("is_current") or not p.get("section_title"):
            continue
        for j in range(i + 1, len(hits)):
            other = hits[j]
            if other.fusion_score < 0.90 * h.fusion_score:
                continue
            q = other.payload
            if (q.get("version_status") == "current" and q.get("family") == p.get("family")
                    and q.get("section_title") == p["section_title"] and other.score >= h.score - 0.02):
                hits[i], hits[j] = hits[j], hits[i]
                break


class VectorStore:
    def __init__(self):
        if settings.qdrant_url:
            # a Qdrant server authenticates the API with its own key ("api-key" header), if configured
            self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
            self.mode = f"server:{settings.qdrant_url}"
        else:
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(settings.qdrant_path))
            self.mode = f"embedded:{settings.qdrant_path}"
        self.collection = settings.collection
        if self.client.collection_exists(self.collection):
            vectors = self.client.get_collection(self.collection).config.params.vectors
            if isinstance(vectors, models.VectorParams):
                self._upgrade_legacy(vectors.size)

    def _upgrade_legacy(self, dim: int):
        """Copy registered legacy points without changing original IDs, vectors or citations."""
        legacy = self.collection
        self.collection = legacy + "_hybrid"
        self.ensure_collection(dim)
        for doc in list_docs():
            filt = _doc_filter(doc["doc_id"])
            count = self.client.count(self.collection, count_filter=filt, exact=True).count
            if count == doc["num_chunks"]:
                continue
            # A previous copy may have stopped mid-document. Only fill missing IDs.
            source = self.client.count(legacy, count_filter=filt, exact=True).count
            if source != doc["num_chunks"]:
                raise RuntimeError(f"Incomplete legacy index for {doc['doc_id']}. Restore its matching storage backup.")
            for batch in self._batches(legacy, filt):
                existing = {p.id for p in self.client.retrieve(self.collection, ids=[p.id for p in batch],
                                                                with_payload=False)}
                missing = [p for p in batch if p.id not in existing]
                if missing:
                    self.upsert([p.id for p in missing], [p.vector for p in missing], [p.payload for p in missing])

    def _batches(self, collection, filt):
        offset = None
        while True:
            batch, offset = self.client.scroll(collection, scroll_filter=filt, offset=offset, limit=64,
                                               with_payload=True, with_vectors=True)
            yield batch
            if offset is None:
                break

    def ensure_collection(self, dim: int):
        with _q_lock:
            if self.client.collection_exists(self.collection):
                info = self.client.get_collection(self.collection)
                params = info.config.params
                if (not isinstance(params.vectors, dict) or "dense" not in params.vectors
                        or params.vectors["dense"].distance != models.Distance.COSINE
                        or "sparse" not in (params.sparse_vectors or {})
                        or params.sparse_vectors["sparse"].modifier != models.Modifier.IDF):
                    raise RuntimeError(f"Incompatible hybrid vector schema in {self.collection}.")
                existing = params.vectors["dense"].size
                if existing != dim:
                    raise RuntimeError(
                        f"Collection '{self.collection}' has dim {existing} but the embedder produces {dim}. "
                        "Use a different QDRANT_COLLECTION or re-index (scripts/reset_index.sh)."
                    )
                return
            self.client.create_collection(
                self.collection,
                vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
            if not settings.qdrant_url:
                return  # embedded mode filters without payload indexes
            for field, schema in [
                ("doc_id", models.PayloadSchemaType.KEYWORD),
                ("family", models.PayloadSchemaType.KEYWORD),
                ("is_current", models.PayloadSchemaType.BOOL),
            ]:
                self.client.create_payload_index(self.collection, field, schema)

    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict]):
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ValueError("Expected exactly one embedding and payload per chunk.")
        with _q_lock:
            for start in range(0, len(ids), 64):
                batch = slice(start, start + 64)
                points = [models.PointStruct(id=i, vector={"dense": v, "sparse": sparse_document(p)}, payload=p)
                          for i, v, p in zip(ids[batch], vectors[batch], payloads[batch])]
                self.client.upsert(self.collection, points=points, wait=True)

    def search(self, vector, limit: int, doc_ids: list[str] | None = None,
               families: list[str] | None = None, *, question: str = ""):
        # Only registered documents are searchable, including after an interrupted upload.
        allowed = {d["doc_id"] for d in list_docs() if families is None or d["family"] in families}
        if doc_ids is not None:
            allowed.intersection_update(doc_ids)
        if not allowed or limit < 1:
            return []
        filt = models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=sorted(allowed)))])
        sparse = sparse_vector(question, query=True)
        with _q_lock:
            dense_hits = self.client.query_points(self.collection, query=vector, using="dense",
                                                  query_filter=filt, limit=limit, with_payload=True).points
            lexical_hits = self.client.query_points(self.collection, query=sparse, using="sparse",
                                                    query_filter=filt, limit=limit, with_payload=True,
                                                    with_vectors=["dense"]).points if sparse.indices else []
        # Reciprocal rank fusion compares ranks, never raw BM25 and cosine values.
        # Keep cosine separately so the existing relevance threshold still has meaning.
        hits = {}
        for channel, rows in (("dense", dense_hits), ("sparse", lexical_hits)):
            for rank, point in enumerate(rows, 1):
                if point.id not in hits:
                    score = point.score if channel == "dense" else cosine(vector, point.vector["dense"])
                    hits[point.id] = SimpleNamespace(id=point.id, payload=point.payload, score=score,
                                                     fusion_score=0.0, dense_rank=None, sparse_rank=None)
                hit = hits[point.id]
                setattr(hit, channel + "_rank", rank)
                hit.fusion_score += 1 / (10 + rank)
        ranked = sorted(hits.values(), key=lambda h: (-h.fusion_score, -h.score, str(h.id)))
        _prefer_current(ranked, question)
        return ranked[:limit]

    def chunks_of_doc(self, doc_id: str) -> list:
        with _q_lock:
            pts = [p for batch in self._batches(self.collection, _doc_filter(doc_id)) for p in batch]
        return sorted(pts, key=lambda p: p.payload["chunk_index"])

    def adjacent_chunks(self, payload):
        index = payload["chunk_index"]
        ids = [chunk_id(payload["doc_id"], i) for i in (index - 1, index + 1) if i >= 0]
        with _q_lock:
            return self.client.retrieve(self.collection, ids=ids, with_payload=True, with_vectors=["dense"])

    def get_chunk(self, chunk_id: str):
        with _q_lock:
            pts = self.client.retrieve(self.collection, ids=[chunk_id], with_payload=True)
        return pts[0] if pts else None

    def set_doc_payload(self, doc_id: str, payload: dict):
        with _q_lock:
            self.client.set_payload(
                self.collection,
                payload=payload,
                points=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]),
            )

    def delete_doc(self, doc_id: str):
        with _q_lock:
            self.client.delete(
                self.collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])
                ),
            )

    def count(self) -> int:
        with _q_lock:
            if not self.client.collection_exists(self.collection):
                return 0
            return self.client.count(self.collection).count


_vs: VectorStore | None = None


def vector_store() -> VectorStore:
    global _vs
    with _q_lock:
        if _vs is None:
            _vs = VectorStore()
        return _vs
