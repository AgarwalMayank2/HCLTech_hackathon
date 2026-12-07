"""Query-time pipeline (mirrors the architecture diagram):

  query -> dense + sparse search -> reciprocal rank fusion -> relevance gate
        -> version comparison (same clause in every version of each retrieved document, diffed)
        -> cross-reference expansion -> Qwen3-4B grounded answer (JSON: claims + comparisons)
        -> citation / grounding verification -> answer with citations and per-version comparison
           | abstain / ask for clarification
        -> audit log (-> feedback, which can re-enter the LLM step with a clarification)
"""
from __future__ import annotations

import difflib
import re
import time
from types import SimpleNamespace

from . import audit
from .config import settings
from .embeddings import get_embedder, tokens
from .indexing import location_of
from .llm import LLMError, get_llm
from .store import cosine, vector_store
from .versioning import compare_versions, tag_for, version_label

_NUM = re.compile(r"\d+(?:[.,:/-]\d+)*")
_STALE_WORDS = re.compile(r"supersed|previous|earlier|older|outdated|draft|former|unknown|unverified|not yet", re.I)


def _nums(text: str) -> set[str]:
    out = set()
    for n in _NUM.findall(text):
        out.add(n.replace(",", ""))
        out.update(re.split(r"[.,:/-]", n))
    return out


def _source(label: str, point) -> dict:
    p = point.payload
    url = f"/documents/{p['doc_id']}/file"
    if p.get("file_type") == "pdf" and p.get("page_start"):
        url += f"#page={p['page_start']}"
    return {
        "label": label, "chunk_id": str(point.id), "doc_id": p["doc_id"], "title": p["title"], "family": p["family"],
        "version": p.get("version"), "version_label": version_label(p), "effective_date": p.get("effective_date"),
        "version_status": p.get("version_status"), "version_tag": tag_for(p),
        "location": location_of(p), "section_id": p.get("section_id"), "clause_ids": p.get("clause_ids") or [],
        "page": p.get("page_start"), "text": p["text"],
        "score": round(float(point.score), 4) if getattr(point, "score", None) is not None else None,
        "dense_rank": getattr(point, "dense_rank", None), "sparse_rank": getattr(point, "sparse_rank", None),
        "fusion_score": getattr(point, "fusion_score", None), "page_end": p.get("page_end"),
        "url": url, "passage_url": f"/chunks/{point.id}",
    }


def _models() -> dict:
    return {"embedder": get_embedder().name, "llm": get_llm().name, "vector_store": vector_store().mode}


# Source labels the model writes inline ("[S2]", "according to S1.1.5" = label S1 + para 1.5) are not facts: remove them
# before checking numbers, otherwise "S1.1.5" reads as the number 1.1.5 and a correct claim is dropped.
_SRC_LABEL = re.compile(r"\[?\bS\d+\b\]?|\[?\bS\d+(?=\.\d)")

# A "claim" that only says the sources do not cover the question is an abstention, not an answer.
_NOT_COVERED = re.compile(
    r"\bnot\s+(?:directly\s+|explicitly\s+|specifically\s+|clearly\s+)?"
    r"(?:addressed|stated|specified|mentioned|covered|defined|described|discussed|found|provided|included)\s+"
    r"(?:in|by|within)\s+(?:any\s+of\s+)?(?:the\s+)?(?:provided\s+|given\s+|supplied\s+|uploaded\s+|available\s+|retrieved\s+)?"
    r"(?:sources?|documents?|passages?|texts?|context)\b", re.I)


def _support(text: str, evidence: str, q_nums: set[str]) -> tuple[set[str], float]:
    """(numbers in text that are not in the evidence or the question, share of content words found in evidence)"""
    text = _SRC_LABEL.sub(" ", text)
    st = set(tokens(text))
    return _nums(text) - _nums(evidence) - q_nums, len(st & set(tokens(evidence))) / max(1, len(st))


def _evidence(s: dict) -> str:
    return f"{s['title']} {s['version_label']} {s.get('effective_date') or ''} {s['location']} {s['text']}"


def verify_claims(claims: list[dict], sources: dict[str, dict], question: str = "") -> tuple[list[dict], list[dict]]:
    """Grounding check: each claim must cite >=1 provided source, its numbers must occur in the cited text (or in the
    user's question - the user's own premise, e.g. "a purchase of USD 20,000", may be restated) and enough of its
    content words must come from the cited text. Returns (kept, dropped)."""
    kept, dropped = [], []
    q_nums = _nums(question)
    for c in claims:
        stmt = (c.get("statement") or "").strip()
        cites = [x.strip().strip("[]") for x in c.get("citations") or []]
        cites = [x for x in dict.fromkeys(cites) if x in sources]
        if not stmt:
            continue
        if not cites:
            dropped.append({"statement": stmt, "reason": "no valid citation"})
            continue
        cited = [sources[x] for x in cites]
        missing_nums, support = _support(stmt, " ".join(_evidence(s) for s in cited), q_nums)
        if missing_nums:
            dropped.append({"statement": stmt, "reason": f"number(s) {sorted(missing_nums)} not in cited source", "citations": cites})
            continue
        if support < settings.min_claim_support:
            dropped.append({"statement": stmt, "reason": f"low lexical support ({support:.2f})", "citations": cites})
            continue
        if all(s["version_tag"] != "CURRENT" for s in cited) and not _STALE_WORDS.search(stmt):
            tags = sorted({s["version_tag"].lower() for s in cited})
            stmt = f"[Source status: {' / '.join(tags)}] {stmt}"
        kept.append({"statement": stmt, "citations": cites, "support": round(support, 2)})
    return kept, dropped


def _position(src: dict, says: str, origin: str) -> dict:
    return {"source": src["label"], "says": says, "doc_id": src["doc_id"], "title": src["title"],
            "version_label": src["version_label"], "version_tag": src["version_tag"],
            "effective_date": src.get("effective_date"), "location": src["location"], "origin": origin}


def verify_comparisons(comparisons: list[dict], sources: dict[str, dict], question: str = "") -> tuple[list[dict], list[dict]]:
    """Each position of a comparison must be supported by ITS OWN source (numbers + wording). A comparison is kept
    if at least two verified positions from two different documents/versions remain."""
    kept, dropped = [], []
    q_nums = _nums(question)
    for comp in comparisons or []:
        positions = []
        for pos in comp.get("positions") or []:
            lab = (pos.get("source") or "").strip().strip("[]")
            says = (pos.get("says") or "").strip()
            if lab not in sources or not says:
                dropped.append({"aspect": comp.get("aspect"), "says": says, "reason": "no valid source"})
                continue
            missing_nums, support = _support(says, _evidence(sources[lab]), q_nums)
            if missing_nums or support < settings.min_claim_support:
                reason = f"number(s) {sorted(missing_nums)} not in source" if missing_nums else f"low support ({support:.2f})"
                dropped.append({"aspect": comp.get("aspect"), "says": says, "source": lab, "reason": reason})
                continue
            positions.append(_position(sources[lab], says, "model"))
        if len({p["doc_id"] for p in positions}) >= 2:
            kept.append({"aspect": (comp.get("aspect") or "difference").strip(), "positions": positions, "origin": "model"})
    return kept, dropped


def _clauses(text: str) -> list[str]:
    return [x.strip() for x in text.split("\n") if x.strip()]


def comparisons_from_version_diff(changes, sources: dict[str, dict], question: str) -> list[dict]:
    """Safety net when the model did not report a version difference: for each changed clause pair, quote the
    differing clause lines of both versions verbatim (so they are grounded by construction). Only clause lines that
    share a content word with the question are used, so unrelated edits in the same section are not reported."""
    by_chunk = {s["chunk_id"]: s for s in sources.values()}
    q = set(tokens(question))
    out = []
    for ch in changes:
        if not ch.changes or ch.old_chunk_id not in by_chunk or ch.new_chunk_id not in by_chunk:
            continue
        old_s, new_s = by_chunk[ch.old_chunk_id], by_chunk[ch.new_chunk_id]
        a, b = _clauses(old_s["text"]), _clauses(new_s["text"])
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            old_txt, new_txt = " ".join(a[i1:i2]), " ".join(b[j1:j2])
            if not q & (set(tokens(old_txt)) | set(tokens(new_txt))):
                continue
            out.append({"aspect": f"{ch.title} - {new_s['location']}", "origin": "version-diff", "positions": [
                _position(new_s, new_txt or "(not present in this version)", "version-diff"),
                _position(old_s, old_txt or "(not present in this version)", "version-diff")]})
    return out[:3]


_COMPARE_Q = re.compile(r"\b(compare[sd]?|comparison|differ|difference|different|versus|vs\.?|changed?)\b", re.I)


def comparisons_from_sources(question: str, claims: list[dict], sources: dict[str, dict]) -> list[dict]:
    """Safety net for comparison questions (and conflicts) when the model answered in prose only: for each document
    the claims cite, quote verbatim the clause line that best matches the question and the claims."""
    focus = set(tokens(question + " " + " ".join(c["statement"] for c in claims))) - {"compare", "comparison", "differ", "difference"}
    per_doc: dict[str, dict] = {}
    for lab in dict.fromkeys(l for c in claims for l in c["citations"]):
        per_doc.setdefault(sources[lab]["doc_id"], sources[lab])
    if len(per_doc) < 2:
        return []
    positions = []
    for s in per_doc.values():
        lines = _clauses(s["text"])
        best = max(lines, key=lambda ln: len(focus & set(tokens(ln))))
        positions.append(_position(s, best, "verbatim-clauses"))
    return [{"aspect": "as asked", "positions": positions, "origin": "verbatim-clauses"}]


_XREF_ANNEX = re.compile(r"\b(annex|appendix|schedule|attachment)\s+([A-Z0-9]{1,3})\b", re.I)
_XREF_SECTION = re.compile(r"\b(?:section|clause|paragraph|§)\s*(\d+(?:\.\d+)*)", re.I)


def expand_continuations(hits, have_ids: set[str], limit: int = 2) -> list:
    """Bring in adjacent pieces of the same split clause, even when a bullet lacks the query words."""
    out = []
    for hit in hits:
        p = hit.payload
        if not p.get("clause_ids"):
            continue
        for other in vector_store().adjacent_chunks(p):
            q = other.payload
            if (str(other.id) in have_ids or abs(q["chunk_index"] - p["chunk_index"]) != 1
                    or q.get("section_path") != p.get("section_path")):
                continue
            shared = set(q.get("clause_ids") or []).intersection(p["clause_ids"])
            # A short paragraph repeated verbatim for overlap needs no expansion.
            if shared and not set(q["text"].splitlines()).intersection(p["text"].splitlines()):
                have_ids.add(str(other.id))
                out.append(other)
                if len(out) == limit:
                    return out
    return out


def expand_cross_references(hits, have_ids: set[str], limit: int = 2) -> list:
    """Pull in the chunk(s) that a kept passage explicitly refers to ('cities listed in Annex A', 'see section 4.2')
    from the same document."""
    vs = vector_store()
    out = []
    for h in hits:
        text = h.payload["text"]
        refs_annex = {m.group(1).lower() + " " + m.group(2).lower() for m in _XREF_ANNEX.finditer(text)}
        refs_sec = {m.group(1) for m in _XREF_SECTION.finditer(text)}
        if not refs_annex and not refs_sec:
            continue
        for c in vs.chunks_of_doc(h.payload["doc_id"]):
            if str(c.id) in have_ids or len(out) >= limit:
                continue
            title = (c.payload.get("section_title") or "").lower()
            sec = c.payload.get("section_id")
            hit_annex = any(title.startswith(r) or f" {r} " in f" {title} " for r in refs_annex)
            hit_sec = sec in refs_sec or bool(set(c.payload.get("clause_ids") or []) & refs_sec)
            if hit_annex or (hit_sec and sec != h.payload.get("section_id")):
                out.append(c)
                have_ids.add(str(c.id))
    return out


def _abstain_text(missing: str) -> str:
    base = "The uploaded documents do not establish this."
    if missing:
        base += f" {missing.strip()}"
    return base + " Please check the relevant policy or ask the policy owner."


def _comparison_text(comparisons: list[dict]) -> str:
    lines = []
    for c in comparisons:
        lines.append(f"- {c['aspect']}:")
        for p in c["positions"]:
            lines.append(f"    {p['title']} {p['version_label']} ({p['version_tag'].lower()}): {p['says']} [{p['source']}]")
    return "\n".join(lines)


def ask(question: str, parent_query_id: str | None = None, top_k: int | None = None) -> dict:
    t0 = time.time()
    top_k = top_k or settings.top_k
    vs = vector_store()
    flags: dict = {}
    if vs.count() == 0:
        msg = "No documents have been uploaded yet. Upload your policy documents first."
        return _finish(t0, question, parent_query_id, "insufficient_evidence", msg, [], [], {}, [], [], [],
                       {"empty_index": True}, "", msg)

    # 1. dense + sparse retrieval and reciprocal rank fusion
    qvec = get_embedder().embed_query(question)
    candidates = vs.search(qvec, settings.candidate_k, question=question)
    best = max((h.score for h in candidates), default=0.0)

    flags["best_score"] = round(best, 4)
    # 2. relevance gate (stage 1: retrieval score)
    kept = [h for h in candidates if h.score >= settings.min_relevance and h.score >= best - settings.relative_cutoff][:top_k]
    retrieval_log = [_source(f"R{i + 1}", h) for i, h in enumerate(candidates[:top_k])]
    if not kept:
        near = list(dict.fromkeys(h.payload["title"] for h in candidates[:4] if h.score >= settings.min_relevance - 0.1))
        if len(tokens(question)) <= 2 and len(near) >= 2:
            clar = f"Your question is quite general. Which policy or situation do you mean - for example {', '.join(near[:3])}?"
            return _finish(t0, question, parent_query_id, "needs_clarification", clar, [], [], {}, retrieval_log, [], [],
                           {"vague_question": True, "best_score": round(best, 4)}, clar, "", candidates=retrieval_log)
        msg = (f"No passage in the uploaded documents is relevant enough to answer this "
               f"(best match score {best:.2f} < threshold {settings.min_relevance:.2f}).")
        return _finish(t0, question, parent_query_id, "insufficient_evidence", _abstain_text(msg), [], [], {},
                       retrieval_log, [], [], {"low_relevance": True, "best_score": round(best, 4)}, "", msg,
                       candidates=retrieval_log)

    # 3. version comparison: the same clause from every version of each retrieved document
    changes, version_extra, version_notes = compare_versions(kept, location_of)
    have_ids = {str(h.id) for h in kept + version_extra}
    continuations = expand_continuations(kept, have_ids)
    xref_extra = expand_cross_references(kept + version_extra + continuations, have_ids)
    extra = [SimpleNamespace(id=e.id, payload=e.payload, score=cosine(qvec, e.vector["dense"])) for e in continuations + version_extra + xref_extra]
    # context budget: version counterparts and cross-references take priority over low-ranked retrieved passages
    n_kept = max(3, settings.max_sources - len(extra))
    used = kept[:n_kept] + extra[: max(0, settings.max_sources - min(n_kept, len(kept)))]
    if extra:
        flags["context_added"] = [f"{e.payload['title']} {version_label(e.payload)} {location_of(e.payload)}" for e in extra]
    ordered = sorted(used, key=lambda h: not h.payload.get("is_current"))
    sources = {f"S{i + 1}": _source(f"S{i + 1}", h) for i, h in enumerate(ordered)}
    if any(c.changes for c in changes):
        flags["version_change"] = True
    if any(s["version_tag"] == "UNKNOWN VERSION STATUS" for s in sources.values()):
        flags["unknown_version_status"] = True

    # 4. grounded generation (stage 2 relevance gate: the model may abstain / ask for clarification)
    try:
        out = get_llm().answer(question, list(sources.values()), version_notes)
    except (LLMError, Exception) as e:  # noqa: BLE001 - surface model-server problems as an explicit status
        return _finish(t0, question, parent_query_id, "error", f"The language model is unavailable: {e}", [], [],
                       sources, list(sources.values()), version_notes, changes, {"llm_error": True}, "", "",
                       candidates=retrieval_log)

    # 5. verification
    status = out.get("status", "insufficient_evidence")
    kept_claims, dropped = verify_claims(out.get("claims") or [], sources, question)
    comparisons, dropped_pos = verify_comparisons(out.get("comparisons") or [], sources, question)
    if dropped:
        flags["dropped_unsupported_claims"] = dropped
    if dropped_pos:
        flags["dropped_comparison_positions"] = dropped_pos
    missing = (out.get("missing_evidence") or "").strip()
    clar = (out.get("clarifying_question") or "").strip()

    # "X is not addressed in the provided sources" is the model abstaining in prose: it must not be shown as an
    # answered claim. Move it to "not covered"; if nothing else remains, the answer becomes an abstention.
    not_covered = [c for c in kept_claims if _NOT_COVERED.search(c["statement"])]
    if not_covered:
        kept_claims = [c for c in kept_claims if c not in not_covered]
        flags["not_covered_claims"] = [c["statement"] for c in not_covered]
        if not missing:
            missing = " ".join(re.sub(r"^\[Source status:[^\]]*\]\s*", "", c["statement"]) for c in not_covered)

    if status in ("answered", "conflict") and kept_claims and flags.get("version_change") and not any(
            len({p["version_label"] for p in c["positions"]}) >= 2 and len({p["title"] for p in c["positions"]}) == 1
            for c in comparisons):
        auto = comparisons_from_version_diff(changes, sources, question)
        if auto:
            comparisons += auto
            flags["comparison_from_version_diff"] = True
    if status in ("answered", "conflict") and kept_claims and not comparisons and (status == "conflict" or _COMPARE_Q.search(question)):
        auto = comparisons_from_sources(question, kept_claims, sources)
        if auto:
            comparisons += auto
            flags["comparison_from_cited_clauses"] = True
    if status in ("answered", "conflict") and not kept_claims and not comparisons:
        status, missing = "insufficient_evidence", missing or "The model's statements could not be verified against the retrieved passages."
    if status == "conflict":
        # a conflict needs CURRENT sources from two different documents; differences between versions of one
        # document are version changes, shown in the comparison
        fams = {sources[p["source"]]["family"] for c in comparisons for p in c["positions"]
                if p["version_tag"] in ("CURRENT", "UNKNOWN VERSION STATUS")}
        fams |= {sources[l]["family"] for c in kept_claims for l in c["citations"]
                 if sources[l]["version_tag"] in ("CURRENT", "UNKNOWN VERSION STATUS")}
        if len(fams) >= 2:
            flags["conflict"] = True
        else:
            status = "answered"
            flags["conflict_downgraded"] = "model reported a conflict between versions of one document; shown as a version comparison"
    if status == "needs_clarification" and not clar:
        status = "insufficient_evidence"

    if status in ("answered", "conflict"):
        answer = " ".join(f"{c['statement']} [{', '.join(c['citations'])}]" for c in kept_claims)
        if status == "conflict":
            answer = "Conflicting provisions found - please confirm with the policy owner. " + answer
        if comparisons:
            answer += "\n\nWhat each document / version says:\n" + _comparison_text(comparisons)
        if missing:
            answer += f"\n\nNot covered by the documents: {missing}"
    elif status == "needs_clarification":
        kept_claims, comparisons, answer = [], [], clar
    else:
        kept_claims, comparisons, answer = [], [], _abstain_text(missing)

    return _finish(t0, question, parent_query_id, status, answer.strip(), kept_claims, comparisons, sources,
                   list(sources.values()), version_notes, changes, flags, clar, missing, candidates=retrieval_log)


_BRIEF = ("label", "chunk_id", "doc_id", "title", "version", "version_label", "version_tag", "section_id", "location",
          "score", "passage_url", "page", "page_end", "clause_ids", "dense_rank", "sparse_rank", "fusion_score")


def _finish(t0, question, parent_query_id, status, answer, claims, comparisons, sources, retrieved, version_notes,
            changes, flags, clar, missing, candidates=()) -> dict:
    labels = [lab for c in claims for lab in c["citations"]] + [p["source"] for c in comparisons for p in c["positions"]]
    used = [sources[lab] for lab in dict.fromkeys(labels)]
    latency = int((time.time() - t0) * 1000)
    models = _models()
    qid = audit.log_query(kind="ask", question=question, status=status, answer=answer, citations=used,
                          retrieved=retrieved, version_notes=version_notes, flags=flags, models=models,
                          latency_ms=latency, parent_query_id=parent_query_id)
    return {
        "query_id": qid, "status": status, "abstained": status in ("insufficient_evidence", "needs_clarification", "error"),
        "answer": answer, "claims": claims, "comparisons": comparisons, "citations": used,
        "clarifying_question": clar or None, "missing_evidence": missing or None, "version_notes": version_notes,
        "version_changes": [c.__dict__ for c in changes], "flags": flags,
        "retrieved": [{k: s[k] for k in _BRIEF} for s in retrieved],
        # raw ranked retrieval before the relevance gate (for evaluation / transparency)
        "candidates": [{k: s[k] for k in _BRIEF} for s in candidates],
        "latency_ms": latency, "models": models,
        "disclaimer": "Document-grounded information only - not legal or compliance approval.",
    }
