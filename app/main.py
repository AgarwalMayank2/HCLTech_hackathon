"""FastAPI entry point: upload/index documents, edit their metadata, ask grounded questions, feedback, audit.

Local single-user prototype: no sign-in and no roles (the API binds to 127.0.0.1)."""
from __future__ import annotations

import logging
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from . import audit, pipeline
from .config import auth_headers, settings
from .indexing import STATUSES, delete_document, ingest_file, location_of, update_metadata
from .store import get_doc, list_docs, vector_store
from .versioning import tag_for, version_label

# never log request bodies / passages: only method, path, status
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("policy-qa")
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app):
    # load the embedding model before reporting healthy, so the first upload/question is not slowed by loading
    from .embeddings import get_embedder

    emb = get_embedder()
    emb.embed_query("warm-up")
    log.info("embedder ready: %s", emb.name)
    yield


app = FastAPI(title="Policy Document Q&A and Compliance Evidence Assistant", version="2.0.0", lifespan=lifespan)


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=12)


class FeedbackIn(BaseModel):
    query_id: str
    rating: Literal["up", "down", "neutral"]
    comment: str | None = Field(default=None, max_length=4000)
    clarification: str | None = Field(default=None, max_length=2000)


class MetadataIn(BaseModel):
    title: str | None = None
    version: str | None = None
    effective_date: str | None = None
    status: Literal["approved", "draft", "superseded", "retired", "unknown"] | None = None
    version_of: str | None = Field(default=None, description="doc_id this document is a version of, or 'none'")


def _public_doc(d: dict) -> dict:
    keep = ("doc_id", "title", "family", "version", "effective_date", "status", "owner", "classification",
            "filename", "file_type", "page_count", "num_chunks", "ingest_seq", "ingested_at", "version_status",
            "is_current", "superseded_by", "metadata_sources")
    out = {k: d.get(k) for k in keep}
    out["version_label"] = version_label(d)
    out["version_tag"] = tag_for(d)
    return out


@app.get("/", response_class=HTMLResponse)
def ui():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    status = {"collection": vector_store().collection, "retrieval": "dense+bm25-rrf",
              "vector_store": vector_store().mode, "chunks_indexed": vector_store().count(),
              "documents": len(list_docs()), "embed_backend": settings.embed_backend, "llm_backend": settings.llm_backend,
              "embed_model": settings.embed_model, "llm_model": settings.llm_model}
    if settings.llm_backend == "vllm":
        try:
            r = httpx.get(f"{settings.llm_url}/v1/models", timeout=3, headers=auth_headers(settings.llm_api_key))
            if r.status_code == 401:
                status["llm_server"] = {"reachable": True, "authenticated": False, "ready": False,
                                        "error": "service credentials rejected (check SERVICE_API_KEY)"}
            else:
                served = [m["id"] for m in r.json().get("data", [])]
                status["llm_server"] = {"reachable": True, "authenticated": True, "models": served,
                                        "ready": settings.llm_model in served}
        except Exception as e:  # noqa: BLE001
            status["llm_server"] = {"reachable": False, "error": str(e)}
    return status


# --------------------------------------------------------------------------- documents
@app.post("/documents")
def upload(
    files: list[UploadFile] = File(..., description="one or more PDF / DOCX / TXT / MD files"),
    title: str | None = Form(None),
    version: str | None = Form(None),
    effective_date: str | None = Form(None),
    status: str | None = Form(None),
    version_of: str | None = Form(None, description="doc_id of an uploaded document this file is a version of"),
):
    """Upload and index documents. Optional metadata fields override what is read from the document header;
    title/version/effective_date only make sense for a single file."""
    if status and status not in STATUSES:
        raise HTTPException(400, f"status must be one of {STATUSES}")
    overrides = {"status": status, "version_of": version_of}
    if len(files) == 1:
        overrides |= {"title": title, "version": version, "effective_date": effective_date}
    results = []
    for f in files:
        name = Path(f.filename or "upload.txt").name
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / name
            with tmp.open("wb") as fh:
                shutil.copyfileobj(f.file, fh)
            try:
                res = ingest_file(tmp, name, overrides)
                results.append({"filename": name, "ok": True, "doc": _public_doc(res["doc"]),
                                "duplicate": res["duplicate"], "warnings": res["warnings"]})
                log.info("indexed %s (%s chunks)", res["doc"]["doc_id"], res["doc"]["num_chunks"])
            except ValueError as e:
                results.append({"filename": name, "ok": False, "error": str(e)})
            except Exception:
                log.exception("Indexing failed for %s", name)
                results.append({"filename": name, "ok": False, "error": "Indexing failed. Check the embedding service and Qdrant logs."})
    return {"results": results}


@app.get("/documents")
def documents():
    return [_public_doc(d) for d in list_docs()]


def _doc_or_404(doc_id: str) -> dict:
    d = get_doc(doc_id)
    if not d:
        raise HTTPException(404, "Document not found.")
    return d


@app.get("/documents/{doc_id}")
def document(doc_id: str):
    d = _doc_or_404(doc_id)
    fields = ("chunk_index", "section_id", "section_title", "section_path", "clause_ids", "page_start", "page_end", "text")
    chunks = [{"chunk_id": str(p.id), "location": location_of(p.payload), **{k: p.payload.get(k) for k in fields}}
              for p in vector_store().chunks_of_doc(doc_id)]
    return {"doc": _public_doc(d), "chunks": chunks}


@app.patch("/documents/{doc_id}")
def edit_document(doc_id: str, body: MetadataIn):
    _doc_or_404(doc_id)
    try:
        res = update_metadata(doc_id, body.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"doc": _public_doc(res["doc"]), "warnings": res["warnings"]}


@app.get("/documents/{doc_id}/file")
def document_file(doc_id: str):
    d = _doc_or_404(doc_id)
    return FileResponse(d["stored_path"], filename=d["filename"], content_disposition_type="inline")


@app.delete("/documents/{doc_id}")
def remove(doc_id: str):
    if not delete_document(doc_id):
        raise HTTPException(404, "Document not found.")
    return {"deleted": doc_id}


@app.get("/chunks/{chunk_id}")
def chunk(chunk_id: str):
    p = vector_store().get_chunk(chunk_id)
    if not p:
        raise HTTPException(404, "Passage not found.")
    pl = p.payload
    return {"chunk_id": chunk_id, "doc_id": pl["doc_id"], "title": pl["title"], "version_label": version_label(pl),
            "version_tag": tag_for(pl), "effective_date": pl.get("effective_date"), "location": location_of(pl),
            "text": pl["text"]}


# --------------------------------------------------------------------------- Q&A
@app.post("/query")
def query(body: AskIn):
    return pipeline.ask(body.question, top_k=body.top_k)


@app.post("/feedback")
def feedback(body: FeedbackIn):
    q = audit.get_query(body.query_id)
    if not q:
        raise HTTPException(404, "Query not found.")
    followup = None
    if body.clarification:
        # Feedback -> LLM loop of the diagram: re-run the question with the user's clarification
        question = f"{q['question']}\n(Clarification from the user: {body.clarification})"
        followup = pipeline.ask(question, parent_query_id=body.query_id)
    fid = audit.add_feedback(body.query_id, body.rating, body.comment, body.clarification,
                             followup["query_id"] if followup else None)
    return {"feedback_id": fid, "followup": followup}


# --------------------------------------------------------------------------- audit
@app.get("/audit")
def audit_log(limit: int = 100):
    return audit.list_queries(limit)


@app.get("/audit/{query_id}")
def audit_entry(query_id: str):
    q = audit.get_query(query_id)
    if not q:
        raise HTTPException(404, "Query not found.")
    return q


@app.get("/stats")
def stats():
    return audit.stats()
