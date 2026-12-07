"""Offline tests: run the whole API with the hash embedder + extractive stand-in (no vLLM/GPU/model download needed).

    .venv/bin/python -m pytest -q tests/
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_tmp = tempfile.mkdtemp(prefix="policyqa-test-")
os.environ.update({"DATA_DIR": _tmp, "EMBED_BACKEND": "hash", "LLM_BACKEND": "extractive", "MIN_RELEVANCE": "0.2"})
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
