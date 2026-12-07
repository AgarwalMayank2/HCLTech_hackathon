"""FR-04 version awareness.

Ingestion time  -> recompute_family(): decide which document of a family (same normalised title, or set by the
                   user with "version of ...") is current, superseded, draft, ...
Query time      -> compare_versions(): for every family that the retrieved passages come from and that has more
                   than one version, fetch the matching clause of EVERY version (up to MAX_VERSIONS_COMPARED),
                   diff each against the reference (current) version, and return the differing clauses so the LLM
                   can show what each version says, plus 'version notes' for the LLM and the UI.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass

from .config import settings
from .ingestion import is_future, version_key
from .store import db, list_docs, vector_store

TAGS = {
    "current": "CURRENT",
    "current_unverified": "UNKNOWN VERSION STATUS",
    "superseded": "SUPERSEDED",
    "draft": "DRAFT",
    "retired": "RETIRED",
    "not_yet_effective": "NOT YET EFFECTIVE",
}


def version_label(doc_or_payload: dict) -> str:
    v = doc_or_payload.get("version")
    return f"v{v}" if v else f"unversioned (upload #{doc_or_payload.get('ingest_seq', '?')})"


def tag_for(payload: dict) -> str:
    return TAGS.get(payload.get("version_status", ""), "UNKNOWN VERSION STATUS")


def _rank(d: dict) -> tuple:
    return (d.get("effective_date") or "", version_key(d.get("version")), d["ingest_seq"])


def recompute_family(family: str) -> list[str]:
    """Assign version_status / is_current to every document of a family. Returns warnings."""
    docs = list_docs(family)
    warnings: list[str] = []
    if not docs:
        return warnings
    eligible = [d for d in docs if d["status"] in ("approved", "unknown") and not is_future(d["effective_date"])]
    approved = [d for d in eligible if d["status"] == "approved"]
    pool = approved or eligible
    current = max(pool, key=_rank) if pool else None

    if current:
        same_rank = [d for d in pool if d is not current and d.get("effective_date") == current.get("effective_date")
                     and d.get("version") == current.get("version")]
        if same_rank:
            warnings.append(
                f"'{current['title']}': {len(same_rank) + 1} documents share version {current.get('version') or 'unknown'} / "
                f"effective date {current.get('effective_date') or 'unknown'}; the most recently uploaded one is treated as "
                f"current. Set the version or status of the others with Edit."
            )

    updates = []
    for d in docs:
        if current and d["doc_id"] == current["doc_id"]:
            verified = d["status"] == "approved" and (d.get("version") or d.get("effective_date"))
            vs, sup = ("current" if verified else "current_unverified"), None
        elif d["status"] == "draft":
            vs, sup = "draft", None
        elif d["status"] == "retired":
            vs, sup = "retired", None
        elif is_future(d["effective_date"]):
            vs, sup = "not_yet_effective", None
        else:
            vs, sup = "superseded", current["doc_id"] if current else None
        updates.append((vs, int(vs in ("current", "current_unverified")), sup, d["doc_id"]))
        if vs == "current_unverified":
            warnings.append(f"'{d['title']}' has no approved status and/or no version/effective date, so its version "
                            f"status is unknown. You can set it with Edit.")

    with db() as c:
        c.executemany("UPDATE documents SET version_status=?, is_current=?, superseded_by=? WHERE doc_id=?", updates)
    vs_store = vector_store()
    for vs, cur, _, doc_id in updates:
        vs_store.set_doc_payload(doc_id, {"version_status": vs, "is_current": bool(cur)})
    return warnings


# --------------------------------------------------------------------------- query time
@dataclass
class VersionChange:
    family: str
    title: str
    old_chunk_id: str        # the other version's clause
    new_chunk_id: str        # the reference (current) version's clause
    old_version: str
    new_version: str
    old_status: str
    new_status: str
    location_old: str
    location_new: str
    similarity: float
    changes: list[dict]

    def note(self) -> str:
        if not self.changes:
            return (f"{self.title}: the passage from {self.old_version} ({self.old_status}) is unchanged in "
                    f"{self.new_version} ({self.new_status}, {self.location_new}).")
        ex = "; ".join(f"'{c['old'] or '∅'}' → '{c['new'] or '∅'}'" for c in self.changes[:4])
        return (f"{self.title}: {self.old_version} ({self.old_status}, {self.location_old}) differs from "
                f"{self.new_version} ({self.new_status}, {self.location_new}). Changed wording: {ex}.")


def word_diff(a: str, b: str, max_items: int = 6) -> list[dict]:
    wa, wb = a.split(), b.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=wa, b=wb, autojunk=False).get_opcodes():
        if op != "equal":
            out.append({"op": op, "old": " ".join(wa[i1:i2])[:160], "new": " ".join(wb[j1:j2])[:160]})
    return out[:max_items]


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(a=a.split(), b=b.split(), autojunk=False).ratio()


def _counterpart(payload: dict, chunks: list):
    """The chunk of another version that corresponds to `payload`: same section id, then overlapping clause ids,
    then the most similar text. None if nothing in that version is plausibly the same clause."""
    same_sec = [c for c in chunks if payload.get("section_id") and c.payload.get("section_id") == payload.get("section_id")]
    if payload.get("clause_ids"):
        by_clause = [c for c in same_sec if set(c.payload.get("clause_ids") or []) & set(payload["clause_ids"])]
        same_sec = by_clause or same_sec
    pool = same_sec or chunks
    if not pool:
        return None
    best = max(pool, key=lambda c: similarity(payload["text"], c.payload["text"]))
    # without a matching section id require some textual overlap, otherwise the clause does not exist in that version
    if not same_sec and similarity(payload["text"], best.payload["text"]) < 0.35:
        return None
    return best


def compare_versions(hits, location_fn) -> tuple[list[VersionChange], list, list[str]]:
    """Returns (changes, extra chunks to add to the LLM context, notes).

    For each document family among the hits that has 2+ versions, take up to two 'anchor' passages (best hit per
    section), find the same clause in the reference version (current, else the highest-ranked) and in each other
    version, and diff them. Only clauses whose wording differs are added to the context, so the model can state
    what each version says without wasting context on identical text."""
    vs = vector_store()
    changes: list[VersionChange] = []
    extra, notes = [], []
    have = {str(h.id) for h in hits}
    seen_pairs: set[tuple[str, str]] = set()
    by_family: dict[str, list] = {}
    for h in hits:
        by_family.setdefault(h.payload["family"], []).append(h)

    for fam, fam_hits in by_family.items():
        unverified = [h for h in fam_hits if h.payload.get("version_status") == "current_unverified"]
        if unverified:
            notes.append(f"{unverified[0].payload['title']}: version/approval status is unknown (no approved status, version "
                         f"or effective date). Treat its content as unverified.")
        docs = list_docs(fam)
        if len(docs) < 2:
            continue
        current = [d for d in docs if d["is_current"]]
        ref = current[0] if current else max(docs, key=_rank)
        others = sorted([d for d in docs if d["doc_id"] != ref["doc_id"]], key=_rank, reverse=True)
        others = others[: settings.max_versions_compared]
        chunk_cache: dict[str, list] = {}

        def chunks(doc_id):
            if doc_id not in chunk_cache:
                chunk_cache[doc_id] = vs.chunks_of_doc(doc_id)
            return chunk_cache[doc_id]

        anchors, seen_sec = [], set()
        for h in sorted(fam_hits, key=lambda x: -(x.score or 0)):
            key = h.payload.get("section_id") or h.payload.get("section_title")
            if key not in seen_sec:
                seen_sec.add(key)
                anchors.append(h)
            if len(anchors) == 2:
                break

        for a in anchors:
            ref_chunk = a if a.payload["doc_id"] == ref["doc_id"] else _counterpart(a.payload, chunks(ref["doc_id"]))
            if ref_chunk is None:
                notes.append(f"{a.payload['title']}: the passage from {version_label(a.payload)} "
                             f"({a.payload.get('version_status')}) has no counterpart in {version_label(ref)} "
                             f"({ref['version_status']}); it may have been removed.")
                continue
            for od in others:
                oc = a if a.payload["doc_id"] == od["doc_id"] else _counterpart(ref_chunk.payload, chunks(od["doc_id"]))
                if oc is None or (str(oc.id), str(ref_chunk.id)) in seen_pairs:
                    continue
                seen_pairs.add((str(oc.id), str(ref_chunk.id)))
                sim = similarity(oc.payload["text"], ref_chunk.payload["text"])
                changed = sim < settings.version_change_threshold
                if not changed and oc is not a:
                    continue  # identical clause in a version that was not retrieved: nothing to tell
                for c in ((ref_chunk, oc) if changed else (ref_chunk,)):
                    if str(c.id) not in have:
                        extra.append(c)
                        have.add(str(c.id))
                ch = VersionChange(
                    family=fam, title=ref["title"], old_chunk_id=str(oc.id), new_chunk_id=str(ref_chunk.id),
                    old_version=version_label(od), new_version=version_label(ref),
                    old_status=od["version_status"], new_status=ref["version_status"],
                    location_old=location_fn(oc.payload), location_new=location_fn(ref_chunk.payload),
                    similarity=round(sim, 3),
                    changes=word_diff(oc.payload["text"], ref_chunk.payload["text"]) if changed else [],
                )
                changes.append(ch)
                notes.append(ch.note())
    return changes, extra, notes
