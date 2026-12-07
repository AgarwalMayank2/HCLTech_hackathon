"""Persistence: SQLite (document registry, audit log, feedback) + Qdrant (chunk vectors and payloads)."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager

from qdrant_client import QdrantClient, models

from .config import settings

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
class VectorStore:
    def __init__(self):
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url)
            self.mode = f"server:{settings.qdrant_url}"
        else:
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(settings.qdrant_path))
            self.mode = f"embedded:{settings.qdrant_path}"
        self.collection = settings.collection

    def ensure_collection(self, dim: int):
        with _q_lock:
            if self.client.collection_exists(self.collection):
                info = self.client.get_collection(self.collection)
                existing = info.config.params.vectors.size
                if existing != dim:
                    raise RuntimeError(
                        f"Collection '{self.collection}' has dim {existing} but the embedder produces {dim}. "
                        "Use a different QDRANT_COLLECTION or re-index (scripts/reset_index.sh)."
                    )
                return
            self.client.create_collection(
                self.collection, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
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
        with _q_lock:
            self.client.upsert(
                self.collection,
                points=[models.PointStruct(id=i, vector=v, payload=p) for i, v, p in zip(ids, vectors, payloads)],
            )

    def search(self, vector, limit: int, doc_ids: list[str] | None = None, families: list[str] | None = None):
        must = []
        if doc_ids:
            must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids)))
        if families:
            must.append(models.FieldCondition(key="family", match=models.MatchAny(any=families)))
        with _q_lock:
            res = self.client.query_points(
                self.collection, query=vector, query_filter=models.Filter(must=must) if must else None,
                limit=limit, with_payload=True,
            )
        return res.points

    def chunks_of_doc(self, doc_id: str) -> list:
        with _q_lock:
            pts, _ = self.client.scroll(
                self.collection,
                scroll_filter=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]),
                limit=10_000,
                with_payload=True,
                with_vectors=True,
            )
        return sorted(pts, key=lambda p: p.payload["chunk_index"])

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
    if _vs is None:
        _vs = VectorStore()
    return _vs
