"""Integrity checks for the D3M evaluation set (eval/d3m/dataset.json) and its metric functions.

The gold labels are verbatim quotes from the PDF, so they break silently if someone edits a quote or the PDF parser
changes. These tests fail loudly instead. No models needed (pypdf only)."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="policyqa-test-"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "d3m"))

import pytest  # noqa: E402

from app.ingestion import parse_file  # noqa: E402
from metrics import auroc, contains, fact_recall, load_dataset, numbers, retrieval_metrics, token_f1  # noqa: E402

DS = load_dataset()
EXPECTED = {"answer", "abstain", "answer_or_clarify", "abstain_or_answer"}


@pytest.fixture(scope="module")
def page_text():
    parsed = parse_file(ROOT / "eval" / "d3m" / DS["document"]["file"])
    pages: dict[int, list[str]] = {}
    for ln in parsed.lines:
        pages.setdefault(ln.page, []).append(ln.text)
    return {p: " ".join(t) for p, t in pages.items()}


def test_schema():
    ids = [c["id"] for c in DS["cases"]]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    for c in DS["cases"]:
        assert c["expected"] in EXPECTED, c["id"]
        assert c["question"].strip() and c["reference_answer"].strip(), c["id"]
        assert all(isinstance(g, list) and g for g in c.get("must_include", [])), c["id"]
        if c["expected"] == "answer":
            assert c["evidence"], f"{c['id']}: answerable questions need gold evidence"
            assert any(e["grade"] == 2 for e in c["evidence"]), f"{c['id']}: needs a primary (grade 2) evidence item"
        if c["expected"] == "abstain":
            assert not c["evidence"], f"{c['id']}: unanswerable questions have no evidence"


def test_every_quote_is_on_its_labelled_page(page_text):
    for c in DS["cases"]:
        for e in c["evidence"]:
            pages = [p for p, t in page_text.items() if contains(t, e["quote"])]
            if e["page"] == "all":
                # Running headers/footers are printed on every page of the PDF, but the parser keeps them only on the
                # first page (repeated margins on later pages are stripped as boilerplate). The fact must still be
                # extractable, from page 1.
                assert 1 in pages, (c["id"], e["quote"], pages)
            else:
                assert pages == [e["page"]], f"{c['id']}: quote {e['quote']!r} found on pages {pages}, labelled {e['page']}"


def test_clause_anchors_are_on_their_pages(page_text):
    for cl, a in DS["document"]["clauses"].items():
        assert contains(page_text[a["page"]], a["anchor"]), cl


def test_retrieval_metrics():
    ev = [{"quote": "alpha beta", "grade": 2}, {"quote": "gamma", "grade": 1}]
    m = retrieval_metrics(["nothing here", "x Alpha-Beta y", "gamma!"], ev, [1, 2, 3])
    assert m["hit@1"] == 0 and m["hit@2"] == 1
    assert m["recall@1"] == 0 and m["recall@2"] == 0.5 and m["recall@3"] == 1
    assert m["precision@3"] == pytest.approx(2 / 3)
    assert m["rr"] == 0.5 and m["full@2"] == 1
    assert 0 < m["ndcg@3"] < 1


def test_answer_metrics():
    assert fact_recall("Up to INR 10,000.", [["10,000", "10000"], ["200%"]]) == (0.5, [["200%"]])
    assert {"10000", "10", "000"} <= numbers("INR 10,000")
    assert token_f1("the cap is INR 20,000", "INR 20,000 cap") > 0.5
    assert auroc([0.9, 0.8], [0.1, 0.85]) == 0.75
