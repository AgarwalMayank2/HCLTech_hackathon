"""Ingestion pipeline: file -> parse -> metadata -> chunk -> embed (Qwen3-Embedding-0.6B) -> Qdrant + registry -> versioning.
Also: editing a document's metadata after upload (title, version, effective date, status, which document it is a
version of), and deleting documents."""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
from functools import wraps
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

from .chunking import Chunk, chunk_document
from .config import settings
from .embeddings import get_embedder
from .ingestion import SUPPORTED, extract_metadata, family_key, normalise_version, parse_date, parse_file
from .store import chunk_id, db, get_doc, vector_store
from .versioning import recompute_family, version_label

STATUSES = ("approved", "draft", "superseded", "retired", "unknown")


_writer = threading.RLock()


def _serialized(fn):
    """Keep sequence assignment and family changes ordered in the single-worker app."""
    @wraps(fn)
    def run(*args, **kwargs):
        with _writer:
            return fn(*args, **kwargs)
    return run


def _index_points(ids, payloads):
    texts = [f"{p['title']} ({version_label(p)}) - {p['section_path']}\n{p['text']}" for p in payloads]
    vectors = get_embedder().embed_documents(texts)
    if not vectors or len(vectors) != len(ids):
        raise ValueError("Embedding service did not return exactly one vector per chunk.")
    vs = vector_store()
    vs.ensure_collection(len(vectors[0]))
    vs.upsert(ids, vectors, payloads)


def location_of(payload: dict) -> str:
    c = Chunk(
        index=payload.get("chunk_index", 0),
        text="",
        section_id=payload.get("section_id"),
        section_title=payload.get("section_title", ""),
        section_path=payload.get("section_path", ""),
        clause_ids=payload.get("clause_ids") or [],
        page_start=payload.get("page_start"),
        page_end=payload.get("page_end"),
    )
    return c.location()


def _family_from_overrides(overrides: dict) -> str | None:
    """'version_of' = an existing doc_id -> join that document's family (so differently-titled files can still be
    versions of one policy)."""
    target = overrides.get("version_of")
    if target:
        d = get_doc(target)
        if not d:
            raise ValueError(f"version_of: unknown document id '{target}'")
        return d["family"]
    return None


@_serialized
def ingest_file(src_path: Path, filename: str, overrides: dict | None = None) -> dict:
    overrides = {k: v for k, v in (overrides or {}).items() if v not in (None, "")}
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")
    data = Path(src_path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    doc_id = "doc_" + sha[:12]
    existing = get_doc(doc_id)
    if existing:
        return {"doc": existing, "duplicate": True, "warnings": ["Identical file already uploaded; nothing re-indexed."]}

    if overrides.get("status") and overrides["status"] not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    fam = _family_from_overrides(overrides)
    if fam:
        overrides["family"] = fam
    parsed = parse_file(Path(src_path))
    meta = extract_metadata(parsed, filename, overrides)
    if "version" in overrides and not meta.version:
        raise ValueError("Version must contain a number.")
    if "effective_date" in overrides and not meta.effective_date:
        raise ValueError("Invalid effective date. Use YYYY-MM-DD.")
    chunks = chunk_document(parsed.lines, meta.title)
    if not chunks:
        raise ValueError("No indexable text found after chunking.")

    stored = settings.uploads_dir / f"{doc_id}{ext}"

    with db() as c:
        seq = c.execute("SELECT COALESCE(MAX(ingest_seq), 0) + 1 FROM documents").fetchone()[0]
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payloads, ids = [], []
    for ch in chunks:
        ids.append(chunk_id(doc_id, ch.index))
        payloads.append({
            "filename": filename, "sha256": sha, "owner": meta.owner,
            "doc_id": doc_id, "family": meta.family, "title": meta.title, "version": meta.version,
            "effective_date": meta.effective_date, "status": meta.status, "ingest_seq": seq,
            "classification": meta.classification, "file_type": parsed.file_type,
            "chunk_index": ch.index, "text": ch.text, "section_id": ch.section_id, "section_title": ch.section_title,
            "section_path": ch.section_path, "clause_ids": ch.clause_ids, "page_start": ch.page_start,
            "page_end": ch.page_end, "is_current": False, "version_status": "unknown", "ingested_at": now,
        })
    # Publish the registry record only after Qdrant acknowledges all batches.
    try:
        _index_points(ids, payloads)
        shutil.copyfile(src_path, stored)
        with db() as c:
            c.execute(
                """INSERT INTO documents (doc_id, family, title, version, effective_date, status, owner, classification,
                   filename, stored_path, file_type, sha256, page_count, num_chunks, ingest_seq, ingested_at,
                   metadata_sources) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (doc_id, meta.family, meta.title, meta.version, meta.effective_date, meta.status, meta.owner,
                 meta.classification, filename, str(stored), parsed.file_type, sha, parsed.page_count, len(chunks), seq,
                 now, json.dumps(meta.sources)),
            )
        warnings = recompute_family(meta.family)
    except Exception:
        # Retry uses the same IDs. Unregistered points are excluded from search even if cleanup fails.
        with db() as c:
            c.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
        with suppress(Exception):
            vs = vector_store()
            if vs.count():
                vs.delete_doc(doc_id)
        stored.unlink(missing_ok=True)
        with suppress(Exception):
            recompute_family(meta.family)
        raise
    warnings.extend(parsed.warnings)
    for key in ("version", "effective_date", "status"):
        if meta.sources.get(key) in ("missing", "unparseable"):
            warnings.append(f"{key.replace('_', ' ')} not found in the document; recorded as unknown (not guessed). "
                            f"You can set it with Edit.")
    others = [d for d in _family_docs(meta.family) if d["doc_id"] != doc_id]
    if others:
        warnings.insert(0, f"Treated as a version of '{others[0]['title']}' ({len(others)} other version(s) uploaded).")
    return {"doc": get_doc(doc_id), "duplicate": False, "warnings": warnings}


def _family_docs(family: str) -> list[dict]:
    from .store import list_docs

    return list_docs(family)


@_serialized
def update_metadata(doc_id: str, changes: dict) -> dict:
    """Edit metadata after upload. `version_of`: a doc_id to group with, or "none" to make it a standalone document."""
    d = get_doc(doc_id)
    if not d:
        raise KeyError(doc_id)
    upd: dict = {}
    sources = dict(d["metadata_sources"])
    if changes.get("title"):
        upd["title"] = changes["title"].strip()
    if "version" in changes and changes["version"] is not None:
        upd["version"] = normalise_version(changes["version"]) if changes["version"].strip() else None
        if changes["version"].strip() and not upd["version"]:
            raise ValueError("version must contain a number, e.g. 2 or 2.1")
    if "effective_date" in changes and changes["effective_date"] is not None:
        raw = changes["effective_date"].strip()
        upd["effective_date"] = parse_date(raw) if raw else None
        if raw and not upd["effective_date"]:
            raise ValueError("effective_date not understood; use YYYY-MM-DD")
    if changes.get("status"):
        if changes["status"] not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        upd["status"] = changes["status"]
    if changes.get("version_of"):
        if changes["version_of"] == "none":
            upd["family"] = f"{family_key(upd.get('title', d['title']))} [{doc_id}]"
        else:
            target = get_doc(changes["version_of"])
            if not target:
                raise ValueError(f"version_of: unknown document id '{changes['version_of']}'")
            upd["family"] = target["family"]
    if not upd:
        return {"doc": d, "warnings": []}
    for k in upd:
        if k != "family":
            sources[k] = "user"
    fields = dict(upd)
    vs = vector_store()
    if any(k in fields and fields[k] != d[k] for k in ("title", "version")):
        # The dense prompt includes the title and version. Refresh both vectors in place.
        points = vs.chunks_of_doc(doc_id)
        if len(points) != d["num_chunks"]:
            raise ValueError("The index is incomplete. Restore the document before editing.")
        _index_points([p.id for p in points], [p.payload | fields for p in points])
    else:
        vs.set_doc_payload(doc_id, fields)
    upd["metadata_sources"] = json.dumps(sources)
    with db() as c:
        c.execute(f"UPDATE documents SET {', '.join(f'{k}=?' for k in upd)} WHERE doc_id=?", (*upd.values(), doc_id))
    warnings = recompute_family(d["family"])
    new_family = upd.get("family", d["family"])
    if new_family != d["family"]:
        warnings += recompute_family(new_family)
    return {"doc": get_doc(doc_id), "warnings": warnings}


@_serialized
def delete_document(doc_id: str) -> bool:
    d = get_doc(doc_id)
    if not d:
        return False
    vector_store().delete_doc(doc_id)
    with db() as c:
        c.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
    Path(d["stored_path"]).unlink(missing_ok=True)
    recompute_family(d["family"])
    return True
