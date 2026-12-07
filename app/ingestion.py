"""FR-01: parse PDF / DOCX / TXT and extract policy metadata (title, version, effective date, status...)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path


@dataclass
class Line:
    text: str
    page: int | None = None      # 1-based PDF page; None for DOCX/TXT
    is_heading: bool = False     # True when the source format marks it as a heading (DOCX styles, markdown #)


@dataclass
class ParsedDocument:
    lines: list[Line]
    file_type: str
    native_title: str | None = None
    page_count: int | None = None


@dataclass
class DocMetadata:
    title: str
    version: str | None = None
    effective_date: str | None = None       # ISO yyyy-mm-dd
    status: str = "unknown"                 # approved | draft | superseded | retired | unknown
    owner: str | None = None
    classification: str = "internal"        # public | internal | restricted
    family: str = ""                        # normalised title without the version -> groups versions
    sources: dict = field(default_factory=dict)  # where each value came from: header | filename | user | default


SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


# --------------------------------------------------------------------------- parsing
def parse_file(path: Path) -> ParsedDocument:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(path)
    if ext == ".docx":
        return _parse_docx(path)
    if ext in (".txt", ".md"):
        return _parse_text(path.read_text(encoding="utf-8", errors="replace"), ext.lstrip("."))
    raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")


def _parse_pdf(path: Path) -> ParsedDocument:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    lines: list[Line] = []
    for pno, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for raw in text.splitlines():
            if raw.strip():
                lines.append(Line(raw.rstrip(), page=pno))
    title = None
    try:
        if reader.metadata and reader.metadata.title:
            title = str(reader.metadata.title).strip() or None
    except Exception:
        pass
    if not lines:
        raise ValueError("No extractable text found in PDF (scanned PDFs need OCR, which is out of scope).")
    return ParsedDocument(lines, "pdf", title, len(reader.pages))


def _parse_docx(path: Path) -> ParsedDocument:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(path))
    lines: list[Line] = []
    # walk body in order so tables stay where they appear
    for block in d.element.body.iterchildren():
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(block, d)
            txt = p.text.strip()
            if not txt:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            heading = style.startswith("heading") or style == "title"
            lines.append(Line(txt, is_heading=heading and style != "title"))
        elif tag == "tbl":
            for row in Table(block, d).rows:
                cells = [c.text.strip() for c in row.cells]
                # merged cells repeat their text; de-duplicate consecutive repeats
                dedup = [c for i, c in enumerate(cells) if c and (i == 0 or c != cells[i - 1])]
                if dedup:
                    lines.append(Line(" | ".join(dedup)))
    title = (d.core_properties.title or "").strip() or None
    if not lines:
        raise ValueError("DOCX contains no text.")
    return ParsedDocument(lines, "docx", title)


def _parse_text(text: str, file_type: str) -> ParsedDocument:
    lines = []
    for raw in text.splitlines():
        if not raw.strip():
            lines.append(Line(""))  # keep paragraph breaks
            continue
        m = re.match(r"^\s{0,3}#{1,6}\s+(.*)$", raw)
        if m:
            lines.append(Line(m.group(1).strip(), is_heading=True))
        else:
            lines.append(Line(raw.rstrip()))
    if not any(l.text for l in lines):
        raise ValueError("Text file is empty.")
    return ParsedDocument(lines, file_type)


# --------------------------------------------------------------------------- metadata
_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_DATE_PATTERNS = [
    ("%Y-%m-%d", r"\d{4}-\d{2}-\d{2}"),
    ("%d %B %Y", rf"\d{{1,2}}\s+(?:{_MONTHS})\s+\d{{4}}"),
    ("%B %d, %Y", rf"(?:{_MONTHS})\s+\d{{1,2}},\s*\d{{4}}"),
    ("%B %d %Y", rf"(?:{_MONTHS})\s+\d{{1,2}}\s+\d{{4}}"),
    ("%d/%m/%Y", r"\d{1,2}/\d{1,2}/\d{4}"),
]

_HEADER_KEYS = {
    "title": r"(?:policy\s+|document\s+)?title",
    "version": r"version|revision|rev\.?",
    "effective_date": r"effective(?:\s+date|\s+from)?|in\s+effect\s+from",
    "status": r"(?:document\s+|approval\s+)?status",
    "owner": r"(?:policy\s+|document\s+)?owner",
    "classification": r"classification|confidentiality|sensitivity",
}


def parse_date(value: str) -> str | None:
    v = value.strip().rstrip(".")
    for fmt, pat in _DATE_PATTERNS:
        m = re.search(pat, v, re.IGNORECASE)
        if m:
            try:
                return datetime.strptime(m.group(0).title() if "%B" in fmt else m.group(0), fmt).date().isoformat()
            except ValueError:
                continue
    return None


def normalise_version(v: str | None) -> str | None:
    if not v:
        return None
    m = re.search(r"(\d+(?:\.\d+)*)", v)
    return m.group(1) if m else None


def version_key(v: str | None) -> tuple:
    if not v:
        return (-1,)
    return tuple(int(x) for x in v.split("."))


def family_key(title: str) -> str:
    t = title.lower()
    t = re.sub(r"\b(v|ver|version|rev|revision)\.?\s*\d+(\.\d+)*\b", " ", t)
    t = re.sub(r"\b(draft|final|approved|superseded)\b", " ", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return " ".join(t.split())


def extract_metadata(parsed: ParsedDocument, filename: str, overrides: dict | None = None) -> DocMetadata:
    """Read the document header block (first ~40 lines) for 'Key: value' policy metadata.

    Precedence: explicit user override > document header > native file property > filename > default.
    Nothing is invented: a missing version/date stays None and is flagged downstream as 'unknown'."""
    overrides = {k: v for k, v in (overrides or {}).items() if v not in (None, "")}
    found: dict[str, str] = {}
    head = [l.text.strip() for l in parsed.lines[:40] if l.text.strip()]
    for line in head:
        for key, pat in _HEADER_KEYS.items():
            if key in found:
                continue
            m = re.match(rf"^\s*(?:{pat})\s*[:\-–]\s*(.+)$", line, re.IGNORECASE)
            if m:
                found[key] = m.group(1).strip()

    sources: dict[str, str] = {}

    def pick(key, *candidates):
        for src, val in candidates:
            if val:
                sources[key] = src
                return val
        sources[key] = "missing"
        return None

    stem_title = re.sub(r"[_\-]+", " ", Path(filename).stem).strip()
    title = pick(
        "title",
        ("user", overrides.get("title")),
        ("header", found.get("title")),
        ("file_property", parsed.native_title),
        ("first_line", head[0] if head and len(head[0].split()) <= 12 else None),
        ("filename", stem_title),
    )
    # a title such as "Travel Policy v2" carries a version too
    title_ver = re.search(r"\bv(?:er(?:sion)?)?\.?\s*(\d+(?:\.\d+)*)\b", title or "", re.IGNORECASE)
    file_ver = re.search(r"(?:^|[_\-\s])v(\d+(?:\.\d+)*)(?:$|[_\-\s.])", Path(filename).stem, re.IGNORECASE)
    version = normalise_version(
        pick(
            "version",
            ("user", overrides.get("version")),
            ("header", found.get("version")),
            ("title", title_ver.group(1) if title_ver else None),
            ("filename", file_ver.group(1) if file_ver else None),
        )
    )
    eff_raw = pick("effective_date", ("user", overrides.get("effective_date")), ("header", found.get("effective_date")))
    eff = parse_date(eff_raw) if eff_raw else None
    if eff_raw and not eff:
        sources["effective_date"] = "unparseable"

    status_raw = (pick("status", ("user", overrides.get("status")), ("header", found.get("status"))) or "").lower()
    status = "unknown"
    for s in ("approved", "draft", "superseded", "retired", "active"):
        if s in status_raw:
            status = "approved" if s == "active" else s
            break

    cls_raw = (pick("classification", ("user", overrides.get("classification")), ("header", found.get("classification"))) or "").lower()
    if any(w in cls_raw for w in ("restricted", "confidential", "secret")):
        classification = "restricted"
    elif "public" in cls_raw:
        classification = "public"
    else:
        classification = "internal"
        if not cls_raw:
            sources["classification"] = "default"

    owner = pick("owner", ("user", overrides.get("owner")), ("header", found.get("owner")))
    fam = overrides.get("family") or family_key(title or stem_title)
    return DocMetadata(
        title=title or stem_title,
        version=version,
        effective_date=eff,
        status=status,
        owner=owner,
        classification=classification,
        family=fam,
        sources=sources,
    )


def is_future(iso: str | None) -> bool:
    return bool(iso) and date.fromisoformat(iso) > date.today()
