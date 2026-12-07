"""Offline tests: run the whole API with the hash embedder + extractive stand-in (no vLLM/GPU/model download needed).

    .venv/bin/python -m pytest -q tests/
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_tmp = tempfile.mkdtemp(prefix="policyqa-test-")
os.environ.update({"DATA_DIR": _tmp, "QDRANT_URL": "", "QDRANT_COLLECTION": "test_policy_chunks", "EMBED_BACKEND": "hash", "LLM_BACKEND": "extractive", "MIN_RELEVANCE": "0.2"})
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.chunking import chunk_document  # noqa: E402
from app.ingestion import extract_metadata, family_key, parse_date, parse_file  # noqa: E402
from app.main import app  # noqa: E402
from app.pipeline import verify_claims, verify_comparisons  # noqa: E402

CORPUS = ROOT / "eval" / "corpus"
FILES = ["travel_expense_policy_v1.pdf", "travel_expense_policy_v2.docx", "leave_policy.txt",
         "data_retention_standard_v1.txt", "data_retention_standard_v1_1_draft.txt", "remote_work_policy.txt"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        assert c.get("/documents").json() == []  # nothing is preloaded
        handles = [(CORPUS / n).open("rb") for n in FILES]
        r = c.post("/documents", files=[("files", (n, h)) for n, h in zip(FILES, handles)])  # multi-file upload
        for h in handles:
            h.close()
        assert r.status_code == 200 and all(x["ok"] for x in r.json()["results"]), r.text
        yield c


def _docs(c):
    return {(d["title"], d["version"]): d for d in c.get("/documents").json()}


def test_metadata_and_family():
    assert parse_date("1 April 2025") == "2025-04-01"
    assert parse_date("April 1, 2025") == "2025-04-01"
    assert family_key("Travel Policy v2.0") == family_key("Travel Policy (Draft)") == "travel policy"
    m = extract_metadata(parse_file(CORPUS / "travel_expense_policy_v2.docx"), "travel_expense_policy_v2.docx")
    assert (m.version, m.effective_date, m.status) == ("2.0", "2025-04-01", "approved")
    leave = extract_metadata(parse_file(CORPUS / "leave_policy.txt"), "leave_policy.txt")
    assert leave.version is None and leave.effective_date is None and leave.status == "unknown"  # never guessed


def test_chunks_carry_section_clause_and_page():
    p = parse_file(CORPUS / "travel_expense_policy_v1.pdf")
    chunks = chunk_document(p.lines, "Travel and Expense Policy")
    claims = next(c for c in chunks if c.section_id == "4")
    assert "30 days" in claims.text and claims.clause_ids[0] == "4.1" and claims.page_start == 2


def test_version_registry(client):
    docs = _docs(client)
    assert docs[("Travel and Expense Policy", "1.0")]["version_status"] == "superseded"
    assert docs[("Travel and Expense Policy", "2.0")]["version_status"] == "current"
    assert docs[("Data Retention Standard", "1.1")]["version_status"] == "draft"
    assert docs[("Data Retention Standard", "1.0")]["version_status"] == "current"
    assert docs[("Leave Policy", None)]["version_status"] == "current_unverified"


def test_answer_shows_every_version_that_differs(client):
    r = client.post("/query", json={"question": "When must travel expense claims be submitted?"}).json()
    assert r["status"] == "answered" and "15 days" in r["answer"]
    assert r["citations"][0]["version"] == "2.0"
    versions = {p["version_label"] for c in r["comparisons"] for p in c["positions"]}
    assert {"v2.0", "v1.0"} <= versions
    assert "30 days" in r["answer"] and r["flags"].get("version_change")


def test_other_version_is_fetched_even_if_not_retrieved(client):
    # the draft's email clause is pulled in by version comparison and shown next to the approved one
    r = client.post("/query", json={"question": "How long must email be retained?"}).json()
    versions = {p["version_label"] for c in r["comparisons"] for p in c["positions"]}
    assert {"v1.0", "v1.1"} <= versions
    assert "3 years" in r["answer"] and "2 years" in r["answer"]


def test_abstains_when_unsupported(client):
    r = client.post("/query", json={"question": "Can I bring my dog to the office?"}).json()
    assert r["abstained"] and not r["citations"]


def test_verifier_drops_unsupported_numbers():
    src = {"S1": {"label": "S1", "doc_id": "a", "title": "T", "version_label": "v2.0", "effective_date": "2025-04-01",
                  "location": "§4", "text": "Claims must be submitted within 15 days.", "version_tag": "CURRENT"},
           "S2": {"label": "S2", "doc_id": "b", "title": "T", "version_label": "v1.0", "effective_date": "2023-01-01",
                  "location": "§4", "text": "Claims must be submitted within 30 days.", "version_tag": "SUPERSEDED"}}
    kept, dropped = verify_claims([{"statement": "Claims must be submitted within 20 days.", "citations": ["S1"]},
                                   {"statement": "Claims are due within 15 days.", "citations": ["S1"]},
                                   {"statement": "Claims are due within 15 days.", "citations": ["S9"]}], src)
    assert [k["statement"] for k in kept] == ["Claims are due within 15 days."] and len(dropped) == 2
    comps, bad = verify_comparisons([{"aspect": "deadline", "positions": [
        {"source": "S1", "says": "within 15 days"}, {"source": "S2", "says": "within 30 days"}]},
        {"aspect": "wrong", "positions": [{"source": "S1", "says": "within 15 days"}, {"source": "S2", "says": "within 45 days"}]}], src)
    assert len(comps) == 1 and comps[0]["positions"][1]["version_label"] == "v1.0" and len(bad) == 1


def test_edit_metadata_and_regroup(client):
    docs = _docs(client)
    leave = docs[("Leave Policy", None)]
    r = client.patch(f"/documents/{leave['doc_id']}", json={"version": "3", "effective_date": "2024-01-01", "status": "approved"})
    assert r.status_code == 200 and r.json()["doc"]["version_status"] == "current"
    # make the remote work policy a (newer, approved) version of the leave policy, then split it out again
    remote = docs[("Remote Work Policy", "1.2")]
    r = client.patch(f"/documents/{remote['doc_id']}", json={"version_of": leave["doc_id"]}).json()
    assert r["doc"]["family"] == leave["family"]
    # remote work v1.2 is approved and effective 2024-07-01, later than leave v3 (2024-01-01) -> it becomes current
    assert r["doc"]["version_status"] == "current"
    assert _docs(client)[("Leave Policy", "3")]["version_status"] == "superseded"
    r = client.patch(f"/documents/{remote['doc_id']}", json={"version_of": "none"}).json()
    assert r["doc"]["family"] != leave["family"] and r["doc"]["version_status"] == "current"
    assert _docs(client)[("Leave Policy", "3")]["version_status"] == "current"
    assert client.patch(f"/documents/{leave['doc_id']}", json={"effective_date": "not a date"}).status_code == 400


def test_feedback_clarification_loop(client):
    q = client.post("/query", json={"question": "How long is it retained?"}).json()
    fb = client.post("/feedback", json={"query_id": q["query_id"], "rating": "down", "clarification": "email retention"}).json()
    assert fb["followup"]["query_id"] != q["query_id"]
    assert client.get(f"/audit/{fb['followup']['query_id']}").json()["parent_query_id"] == q["query_id"]


def test_delete_document(client):
    d = _docs(client)[("Data Retention Standard", "1.1")]
    assert client.delete(f"/documents/{d['doc_id']}").status_code == 200
    assert client.get(f"/documents/{d['doc_id']}").status_code == 404


def test_revision_subject_and_cross_page_bullets():
    from app.ingestion import ParsedDocument, _pdf_lines

    header = ["CIVIL AVIATION REQUIREMENTS", "SERIES M PART IV", "SECTION 3", "6TH AUGUST, 2010"]
    pages = [
        ["1", "Rev. 4, dated 25th Jan, 2023", "ISSUE I EFFECTIVE: 15th February 2023",
         "Subject: Facilities for passengers", "affected by delays.", "1. Introduction", "1.1 Rules apply."],
        header + ["2", "Rev. 4, dated 25th Jan, 2023", "3.5 Downgrading",
                  "3.5.1 In case the passenger is downgraded", "the airline shall reimburse as follows:",
                  "a) Domestic flights cost 75%."],
        header + ["3", "Rev. 4, dated 25th Jan, 2023", "b) International flights",
                  "• 50% for distances from 1500 to", "3500 km.", "3.6 Other rules", "3.6.1 Policies vary."],
    ]
    doc = ParsedDocument(_pdf_lines(pages), "pdf")
    meta = extract_metadata(doc, "renamed.pdf")
    assert (meta.title, meta.version, meta.effective_date) == ("Facilities for passengers affected by delays.", "4", "2023-02-15")
    assert meta.status == "unknown"
    chunk, = [c for c in chunk_document(doc.lines, meta.title) if c.section_id == "3.5"]
    assert (chunk.page_start, chunk.page_end, chunk.clause_ids) == (2, 3, ["3.5.1"])
    assert "1500 to 3500 km" in chunk.text and "Domestic" in chunk.text and "CIVIL" not in chunk.text


def test_strict_word_limit_overlap_and_pages():
    from app.ingestion import Line

    words = [f"word{i}" for i in range(27)]
    lines = [Line(" ".join(words[:10]), 2), Line(" ".join(words[10:]), 3)]
    chunks = chunk_document(lines, "Policy", max_words=10, overlap_words=0)
    assert [w for c in chunks for w in c.text.split()] == words
    assert [(c.page_start, c.page_end) for c in chunks] == [(2, 2), (3, 3), (3, 3)]
    chunks = chunk_document(lines, "Policy", max_words=10, overlap_words=3)
    assert all(len(c.text.split()) <= 10 for c in chunks)
    assert chunks[0].text.split()[-3:] == chunks[1].text.split()[:3]
    assert (chunks[1].page_start, chunks[1].page_end) == (2, 3)


def test_docx_table_and_unapproved_status(tmp_path):
    from docx import Document

    doc = Document()
    doc.add_paragraph("Title: Claims")
    doc.add_paragraph("Status: Not approved")
    doc.add_heading("Allowances", level=1)
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Domestic rates"
    table.cell(1, 0).text = table.cell(1, 1).text = "100"
    path = tmp_path / "claims.docx"
    doc.save(path)
    parsed = parse_file(path)
    assert extract_metadata(parsed, path.name).status == "unknown"
    assert "Domestic rates\n100 | 100" in chunk_document(parsed.lines, "Claims")[-1].text


def test_renumbered_sections():
    from types import SimpleNamespace
    from app.versioning import _counterpart

    old = {"section_id": "3.5", "section_title": "Foreign carriers", "clause_ids": ["3.5.1"],
           "text": "3.5.1 Foreign carriers follow the compensation rules."}
    unrelated = SimpleNamespace(payload={**old, "section_title": "Downgrading", "text": "3.5.1 Refund for a lower class."})
    moved = SimpleNamespace(payload={**old, "section_id": "3.6", "clause_ids": ["3.6.1"],
                                     "text": old["text"].replace("3.5", "3.6")})
    assert _counterpart(old, [unrelated]) is None
    assert _counterpart(old, [unrelated, moved]) is moved


def test_hybrid_roundtrip_edit_duplicate_and_failed_file(client):
    from app.store import vector_store
    from app.embeddings import get_embedder

    data = b"Title: Boarding Rules\nVersion: 4\n3.5 Downgrading\n3.5.1 Refunds apply to DG-318 passengers."
    files = [("files", ("broken.pdf", b"not a pdf")), ("files", ("rules.txt", data))]
    bad, good = client.post("/documents", files=files).json()["results"]
    assert not bad["ok"] and good["ok"]
    doc_id = good["doc"]["doc_id"]
    vs = vector_store()
    before = vs.count()
    assert client.post("/documents", files={"files": ("copy.txt", data)}).json()["results"][0]["duplicate"]
    assert vs.count() == before
    pts = vs.chunks_of_doc(doc_id)
    assert all(set(p.vector) == {"dense", "sparse"} and p.vector["sparse"].indices for p in pts)
    q = "DG-318"
    hits = vs.search(get_embedder().embed_query(q), 10, doc_ids=[doc_id], question=q)
    assert hits[0].sparse_rank == 1 and hits[0].payload["clause_ids"] == ["3.5.1"]
    assert all(h.payload["doc_id"] == doc_id for h in hits)
    assert vs.search(get_embedder().embed_query(q), 10, doc_ids=[], question=q) == []
    assert client.patch(f"/documents/{doc_id}", json={"title": "Airline ZYX", "version": "5"}).is_success
    changed = vs.chunks_of_doc(doc_id)
    assert pts[0].id == changed[0].id and pts[0].vector["dense"] != changed[0].vector["dense"]
    assert pts[0].vector["sparse"] != changed[0].vector["sparse"]
    assert client.delete(f"/documents/{doc_id}").is_success


def test_preexisting_dense_index_upgrade(monkeypatch, tmp_path):
    from qdrant_client import QdrantClient, models
    from app import store

    path = tmp_path / "legacy"
    client = QdrantClient(path=str(path))
    client.create_collection("old", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    payload = {"doc_id": "demo", "chunk_index": 0, "title": "Example", "text": "Allowance XYZ-21"}
    client.upsert("old", points=[models.PointStruct(id=42, vector=[1., 0.], payload=payload)])
    client.close()
    monkeypatch.setattr(store.settings, "qdrant_path", path)
    monkeypatch.setattr(store.settings, "qdrant_url", "")
    monkeypatch.setattr(store.settings, "collection", "old")
    monkeypatch.setattr(store, "list_docs", lambda: [{"doc_id": "demo", "num_chunks": 1}])
    for _ in range(2):
        vs = store.VectorStore()
        assert vs.collection == "old_hybrid" and vs.count() == vs.client.count("old").count == 1
        hit, = vs.search([1., 0.], 3, question="XYZ-21")
        assert hit.id == 42 and hit.sparse_rank == hit.dense_rank == 1 and hit.score == pytest.approx(1.)
        vs.client.close()


def test_failed_write_can_be_retried(client, monkeypatch):
    from app.store import vector_store

    vs = vector_store()
    original = vs.upsert
    count = vs.count()

    def fail(*args):
        original(*args)
        raise RuntimeError("Simulated interruption after Qdrant write")

    files = {"files": ("retry.txt", b"Title: Retry\n1. Example\n1.1 Test ingestion recovery.")}
    with monkeypatch.context() as mp:
        mp.setattr(vs, "upsert", fail)
        assert not client.post("/documents", files=files).json()["results"][0]["ok"]
    assert vs.count() == count and not any(d["title"] == "Retry" for d in client.get("/documents").json())
    result = client.post("/documents", files=files).json()["results"][0]
    assert result["ok"] and not result["duplicate"]
    assert client.delete("/documents/" + result["doc"]["doc_id"]).is_success


def test_adjacent_parts_and_query_diagnostics(client):
    from app.pipeline import expand_continuations
    from app.store import vector_store

    body = "4.1 " + " ".join(f"term{i}" for i in range(200))
    data = ("Title: Continuation Test\n4. Rules\n" + body).encode()
    doc = client.post("/documents", files={"files": ("long.txt", data)}).json()["results"][0]["doc"]
    parts = [p for p in vector_store().chunks_of_doc(doc["doc_id"]) if p.payload["section_id"] == "4"]
    assert len(parts) == 2
    extra = expand_continuations(parts[:1], {str(parts[0].id)})
    assert [p.id for p in extra] == [parts[1].id]
    assert client.delete("/documents/" + doc["doc_id"]).is_success
    r = client.post("/query", json={"question": "When must travel expense claims be submitted?"}).json()
    assert r["candidates"][0]["sparse_rank"] and r["candidates"][0]["fusion_score"] > 0
    assert r["candidates"][0]["dense_rank"] and "page_end" in r["candidates"][0]


def test_near_tie_preference_respects_history():
    from types import SimpleNamespace
    from app.store import _prefer_current

    payload = {"family": "travel", "section_title": "Flights"}
    old = SimpleNamespace(payload={**payload, "version_status": "superseded"}, fusion_score=.18, score=.75)
    new = SimpleNamespace(payload={**payload, "version_status": "current", "is_current": True}, fusion_score=.17, score=.74)
    pair = [old, new]
    _prefer_current(pair, "What was allowed under version 1?")
    assert pair == [old, new]
    _prefer_current(pair, "Which flights qualify?")
    assert pair == [new, old]


def test_inline_source_label_is_not_a_number():
    # "according to S1.1.5" = source label S1 + para 1.5; it must not be read as the number 1.1.5
    src = {"S1": {"label": "S1", "doc_id": "a", "title": "CAR", "version_label": "v4", "effective_date": None,
                  "location": "§1", "text": "1.5 Airlines are not liable to pay compensation for delays caused by ATC.",
                  "version_tag": "CURRENT"}}
    kept, dropped = verify_claims([{"statement": "Airlines are not liable for ATC delays according to S1.1.5.",
                                    "citations": ["S1"]}], src)
    assert len(kept) == 1 and not dropped


def test_not_covered_prose_becomes_abstention(client, monkeypatch):
    from app import pipeline

    class FakeLLM:
        name = "fake"

        def answer(self, question, sources, notes):
            lab = sources[0]["label"]
            return {"status": "answered", "comparisons": [], "clarifying_question": "", "missing_evidence": "",
                    "claims": [{"statement": "A penalty for late travel expense claims is not directly addressed in "
                                             "the provided sources.", "citations": [lab]}]}

    monkeypatch.setattr(pipeline, "get_llm", lambda: FakeLLM())
    r = client.post("/query", json={"question": "When must travel expense claims be submitted?"}).json()
    assert r["status"] == "insufficient_evidence" and r["abstained"] and not r["claims"]
    assert "not directly addressed" in r["missing_evidence"]
    # a real rule that happens to contain "not" stays an answer
    assert not pipeline._NOT_COVERED.search("Compensation is not payable when the delay is caused by weather.")
    assert not pipeline._NOT_COVERED.search("Refunds are not provided for no-show passengers.")
