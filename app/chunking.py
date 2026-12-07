"""FR-02: structure-aware chunking.

Policy documents are organised as numbered sections and clauses, and citations must point at them.
So instead of fixed-size windows we:
  1. detect headings (DOCX heading styles, markdown '#', numbered short titles such as '4. Expense Claims',
     'Section 4: Claims', ALL-CAPS lines) and keep a heading stack -> section path;
  2. split section bodies into paragraphs, where numbered clauses ('4.1 Claims must ...') and bullets
     always start a new paragraph and keep their clause id;
  3. pack whole paragraphs into chunks of <= CHUNK_MAX_WORDS, never crossing a section boundary; an
     over-long paragraph is split on sentence boundaries with a sentence overlap;
  4. record page range (PDF), section id/title/path and clause ids on every chunk for citations.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import settings
from .ingestion import Line

_NUMBERED = re.compile(r"^\s*(?:section|clause|§)?\s*(\d{1,3}(?:\.\d+)*)[.)]?\s*[:\-–]?\s+(?!(?:km|hrs?|hours?|days?|years?|months?|minutes?|weeks?|percent)\b)(\S.*)$", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[-•*▪●]|\(?[a-z]\)|\(?[ivx]+\))\s+", re.IGNORECASE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")
_META_LINE = re.compile(r"^\s*(?:policy\s+|document\s+)?(?:title|version|revision|effective(?:\s+date)?|status|owner|classification|approved\s+by|applies\s+to|audience)\s*[:\-–]", re.IGNORECASE)


@dataclass
class Paragraph:
    text: str
    pages: set = field(default_factory=set)
    clause_id: str | None = None
    page_spans: list[tuple[int, int, int]] = field(default_factory=list)  # start word, end word, page


@dataclass
class Section:
    sec_id: str | None
    title: str
    path: list[str]
    paragraphs: list[Paragraph] = field(default_factory=list)


@dataclass
class Chunk:
    index: int
    text: str
    section_id: str | None
    section_title: str
    section_path: str
    clause_ids: list[str]
    page_start: int | None
    page_end: int | None

    def location(self) -> str:
        parts = []
        if self.section_id:
            parts.append(f"§{self.section_id} {self.section_title}".strip())
        elif self.section_title:
            parts.append(self.section_title)
        if self.clause_ids:
            cl = self.clause_ids
            parts.append(f"clause {cl[0]}" if len(cl) == 1 else f"clauses {cl[0]}–{cl[-1]}")
        if self.page_start:
            parts.append(f"p.{self.page_start}" if self.page_start == self.page_end else f"pp.{self.page_start}–{self.page_end}")
        return ", ".join(parts) or f"passage {self.index + 1}"


def _words(s: str) -> int:
    return len(s.split())


def _heading_info(line: Line) -> tuple[str | None, str] | None:
    """Return (section_id, title) if the line is a heading, else None."""
    t = line.text.strip()
    if not t or _META_LINE.match(t):
        return None
    m = _NUMBERED.match(t)
    short = _words(t) <= 12 and not re.search(r"[.;,:]$", t)
    if m:
        num, rest = m.group(1), m.group(2).strip()
        prose = re.search(r"\b(shall|must|means?|may|will|should|are|is|has|have|can|refers?)\b"
                          r"|\b(the|of|by|to|on|a|in|and|for|or|with|under)$", rest, re.I)
        if line.is_heading or (short and not prose and rest[:1].isupper() and
                               (num.count(".") < 2 or rest.istitle() or rest.isupper())):
            return num, rest
        return None  # a numbered clause, handled as a paragraph
    if line.is_heading:
        return None, t
    if short and t.isupper() and 1 <= _words(t) <= 8 and re.search(r"[A-Z]{3}", t):
        return None, t.title()
    return None


def build_sections(lines: list[Line], doc_title: str) -> list[Section]:
    sections: list[Section] = [Section(None, "Document header", ["Document header"])]
    stack: list[tuple[int, str]] = []  # (depth, label)
    current_para: Paragraph | None = None
    seen_title_line = False
    active_clause = None

    def flush():
        nonlocal current_para
        if current_para and current_para.text.strip():
            sections[-1].paragraphs.append(current_para)
        current_para = None

    for line in lines:
        t = line.text.strip()
        if not t:
            flush()
            continue
        # the document title line itself is not a section
        if not seen_title_line and t.lower() == doc_title.lower():
            seen_title_line = True
            continue
        h = _heading_info(line)
        if h:
            flush()
            active_clause = None
            sec_id, title = h
            # numbered headings nest by their numbering depth; unnumbered headings are top level
            depth = sec_id.count(".") + 1 if sec_id else 1
            label = f"{sec_id}. {title}" if sec_id else title
            while stack and stack[-1][0] >= depth:
                stack.pop()
            stack.append((depth, label))
            sections.append(Section(sec_id, title, [s for _, s in stack]))
            continue
        m = _NUMBERED.match(t)
        starts_new = bool(m) or bool(_BULLET.match(t)) or line.is_heading or _META_LINE.match(t)
        if starts_new or current_para is None:
            flush()
            if m:
                active_clause = m.group(1)
            current_para = Paragraph(t, {line.page} if line.page else set(),
                                     active_clause if m or _BULLET.match(t) else None)
            if line.page:
                current_para.page_spans.append((0, _words(t), line.page))
        else:
            # PDF line wrap: continue the paragraph (fix hyphenated breaks)
            if current_para.text.endswith("-") and not current_para.text.endswith(" -"):
                current_para.text = current_para.text[:-1] + t
            else:
                current_para.text += " " + t
            if line.page:
                current_para.pages.add(line.page)
                end = _words(current_para.text)
                current_para.page_spans.append((end - _words(t), end, line.page))
    flush()
    return [s for s in sections if s.paragraphs]


def _split_long(p: Paragraph, max_words: int, overlap_words: int) -> list[Paragraph]:
    # Record sentence boundaries as word offsets. An oversized sentence still makes progress.
    words = p.text.split()
    ends = set()
    pos = 0
    for sentence in _SENT_SPLIT.split(p.text):
        pos += _words(sentence)
        ends.add(pos)
    out, start, covered = [], 0, 0
    while covered < len(words):
        limit = min(start + max_words, len(words))
        end = next((i for i in range(limit, covered, -1) if i in ends), limit)
        pages = {pg for lo, hi, pg in p.page_spans if lo < end and hi > start}
        out.append(Paragraph(" ".join(words[start:end]), pages or set(p.pages), p.clause_id))
        covered = end
        # Prefer a whole trailing sentence. Use a word overlap only for very long runs.
        lower = max(start + 1, end - overlap_words)
        start = next((i for i in range(lower, end) if i in ends), lower if end not in ends else end)
    return out


def chunk_document(lines: list[Line], doc_title: str, max_words: int | None = None, overlap_words: int | None = None) -> list[Chunk]:
    max_words = settings.chunk_max_words if max_words is None else max_words
    overlap_words = settings.chunk_overlap_words if overlap_words is None else overlap_words
    if max_words < 1 or overlap_words < 0:
        raise ValueError("Chunk size must be positive and overlap cannot be negative.")
    overlap_words = min(overlap_words, max_words - 1)
    chunks: list[Chunk] = []
    for sec in build_sections(lines, doc_title):
        paras: list[Paragraph] = []
        for p in sec.paragraphs:
            paras.extend(_split_long(p, max_words, overlap_words) if _words(p.text) > max_words else [p])
        group: list[Paragraph] = []

        def emit(group):
            pages = sorted(set().union(*(g.pages for g in group)))
            clause_ids = []
            for g in group:
                if g.clause_id and g.clause_id not in clause_ids:
                    clause_ids.append(g.clause_id)
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text="\n".join(g.text for g in group),
                    section_id=sec.sec_id,
                    section_title=sec.title,
                    section_path=" > ".join(sec.path),
                    clause_ids=clause_ids,
                    page_start=pages[0] if pages else None,
                    page_end=pages[-1] if pages else None,
                )
            )

        # If a full clause and its bullets fit together, start a fresh chunk before splitting them.
        for i, p in enumerate(paras):
            if p.clause_id and group and group[-1].clause_id != p.clause_id:
                size = 0
                for j in range(i, len(paras)):
                    part = paras[j]
                    if part.clause_id != p.clause_id or size > max_words:
                        break
                    size += _words(part.text)
                if size <= max_words < size + sum(_words(g.text) for g in group):
                    emit(group)
                    group = [group[-1]] if _words(group[-1].text) <= min(overlap_words, max_words - size) else []
            if group and _words("\n".join(g.text for g in group + [p])) > max_words:
                emit(group)
                last = group[-1]
                group = [last] if _words(last.text) <= min(overlap_words, max_words - _words(p.text)) else []
            group.append(p)
        if group:
            emit(group)
    return chunks
