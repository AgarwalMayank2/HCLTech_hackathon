"""Stage 1-2 evaluation: PDF parsing, metadata extraction and chunking, on the D3M CAR document.

Runs the app's own parser (app.ingestion.parse_file) and chunker (app.chunking.chunk_document) in-process.
No models, no vector store, no GPU: only pypdf is needed.

  python eval/d3m/eval_ingestion.py                          # current CHUNK_MAX_WORDS / CHUNK_OVERLAP_WORDS
  python eval/d3m/eval_ingestion.py --sweep 120,180,250,350  # compare chunk sizes

Metrics (headline metric of each stage marked with *)
  Parsing    * evidence text coverage   gold quotes + clause anchors present in the extracted text
               page attribution         gold quotes found on their labelled page
  Metadata     title / version / effective date extracted correctly
  Chunking   * evidence integrity       gold quotes contained whole in a single chunk (not cut by a chunk boundary,
                                        a page footer or line-break de-hyphenation)
               clause text preserved    clause opening words present in chunk text (lost when a wrapped first line
                                        is mistaken for a heading: it then only survives as a section title)
               single-chunk answerable  questions whose primary evidence all sits in ONE chunk
               clause attribution       chunk holding a clause's first words lists that clause id
               section attribution      ... and carries the clause's parent section id (e.g. 3.2.2 -> 3.2)
               spurious clause ids      clause ids on chunks that are not clauses of the document ('1937', '0300')
               boilerplate rate         chunks containing running headers/footers ('Rev. 4, dated 25th Jan, 2023')
               chunk size               words per chunk (min / median / max)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="d3m-eval-"))  # app.config creates its data dir on import

from app.chunking import chunk_document  # noqa: E402
from app.config import settings  # noqa: E402
from app.ingestion import extract_metadata, parse_file  # noqa: E402
from metrics import contains, fmt, load_dataset, norm  # noqa: E402


def parent_section(clause: str) -> str:
    return clause.rsplit(".", 1)[0]


def eval_parsing(ds: dict, parsed, filename: str) -> dict:
    doc = ds["document"]
    pages: dict[int, list[str]] = {}
    for ln in parsed.lines:
        pages.setdefault(ln.page, []).append(ln.text)
    page_text = {p: " ".join(t) for p, t in pages.items()}
    full = " ".join(page_text.values())
    quotes = [(c["id"], e) for c in ds["cases"] for e in c["evidence"]]
    anchors = list(doc["clauses"].items())
    found_q = [contains(full, e["quote"]) for _, e in quotes]
    found_a = [contains(full, a["anchor"]) for _, a in anchors]
    on_page = [e["page"] == "all" or contains(page_text.get(e["page"], ""), e["quote"]) for _, e in quotes]
    meta = extract_metadata(parsed, filename)
    title_ok = any(t in norm(meta.title) for t in doc["title_accepted"])
    return {
        "pages_parsed": len(pages), "pages_expected": doc["pages"],
        "evidence_text_coverage": (sum(found_q) + sum(found_a)) / (len(found_q) + len(found_a)),
        "page_attribution": sum(on_page) / len(on_page),
        "missing_quotes": [f"{cid}: {e['quote']}" for (cid, e), ok in zip(quotes, found_q) if not ok],
        "metadata": {
            "extracted": {"title": meta.title, "version": meta.version, "effective_date": meta.effective_date,
                          "status": meta.status, "sources": meta.sources},
            "title_ok": title_ok, "version_ok": meta.version == doc["version"],
            "effective_date_ok": meta.effective_date == doc["effective_date"],
        },
    }


def eval_chunking(ds: dict, chunks) -> dict:
    doc = ds["document"]
    texts = [c.text for c in chunks]
    # evidence integrity: every distinct gold quote inside one chunk
    quotes = {e["quote"] for c in ds["cases"] for e in c["evidence"]}
    split_quotes = sorted(q for q in quotes if not any(contains(t, q) for t in texts))
    # single-chunk answerability: all primary evidence of a question in one chunk
    answerable = [c for c in ds["cases"] if c["evidence"]]
    single, min_chunks = [], []
    for c in answerable:
        prim = [e for e in c["evidence"] if e.get("grade", 1) >= 2]
        single.append(any(all(contains(t, e["quote"]) for e in prim) for t in texts))
        # greedy cover: how many chunks are needed to hold all the evidence (inf if a quote is split)
        need, left = 0, list(range(len(c["evidence"])))
        while left:
            best = max(texts, key=lambda t: sum(contains(t, c["evidence"][i]["quote"]) for i in left))
            got = [i for i in left if contains(best, c["evidence"][i]["quote"])]
            if not got:
                need = None
                break
            need += 1
            left = [i for i in left if i not in got]
        min_chunks.append(need)
    # clause / section attribution
    clause_rows = []
    for cl, a in doc["clauses"].items():
        holder = next((ch for ch in chunks if contains(ch.text, a["anchor"])), None)
        clause_rows.append({
            "clause": cl, "chunk": holder.index if holder else None,
            "clause_ok": bool(holder and cl in holder.clause_ids),
            "section_ok": bool(holder and holder.section_id == parent_section(cl)),
            "page_ok": bool(holder and holder.page_start and holder.page_start <= a["page"] <= (holder.page_end or holder.page_start)),
            "got_section": holder.section_id if holder else None, "got_section_title": holder.section_title if holder else None,
        })
    gold_clauses = set(doc["clauses"])
    spurious = sorted({cid for ch in chunks for cid in ch.clause_ids if cid not in gold_clauses},
                      key=lambda x: [int(p) for p in x.split(".") if p.isdigit()])
    boiler = [re.compile(p, re.I) for p in doc["boilerplate_patterns"]]
    contaminated = [ch.index for ch in chunks if any(b.search(ch.text) for b in boiler)]
    words = [len(t.split()) for t in texts]
    gold_sections = set(doc["sections"])
    section_ids = [ch.section_id for ch in chunks]
    return {
        "n_chunks": len(chunks),
        "words": {"min": min(words), "median": statistics.median(words), "max": max(words)},
        "evidence_integrity": 1 - len(split_quotes) / len(quotes),
        "split_quotes": split_quotes,
        # a clause whose first line was mistaken for a heading loses those words from the chunk text
        "clause_text_preserved": statistics.mean(r["chunk"] is not None for r in clause_rows),
        "clauses_lost_to_headings": [r["clause"] for r in clause_rows if r["chunk"] is None],
        "single_chunk_answerable": sum(single) / len(single),
        "mean_chunks_to_cover_evidence": statistics.mean(n for n in min_chunks if n) if any(min_chunks) else None,
        "clause_attribution": statistics.mean(r["clause_ok"] for r in clause_rows),
        "section_attribution": statistics.mean(r["section_ok"] for r in clause_rows),
        "page_attribution": statistics.mean(r["page_ok"] for r in clause_rows),
        "chunks_without_section_id": sum(1 for s in section_ids if not s) / len(chunks),
        "chunks_with_non_gold_section": sum(1 for s in section_ids if s and s not in gold_sections) / len(chunks),
        "spurious_clause_ids": spurious,
        "boilerplate_rate": len(contaminated) / len(chunks),
        "clause_rows": clause_rows,
        "chunks": [{"index": ch.index, "section_id": ch.section_id, "section_title": ch.section_title,
                    "clause_ids": ch.clause_ids, "pages": [ch.page_start, ch.page_end], "words": len(ch.text.split()),
                    "text_start": ch.text[:90]} for ch in chunks],
    }


def write_report(out: Path, res: dict):
    p, runs = res["parsing"], res["chunking"]
    m = p["metadata"]
    L = ["# D3M evaluation — stage 1-2: parsing, metadata, chunking\n",
         f"Document: `{res['file']}`. Parser and chunker: the app's own (`app/ingestion.py`, `app/chunking.py`). "
         "Headline metrics are in **bold**.\n",
         "## Parsing and metadata\n", "| Metric | Value |", "|---|---|",
         f"| Pages parsed / expected | {p['pages_parsed']} / {p['pages_expected']} |",
         f"| **Evidence text coverage** (gold quotes + clause anchors found in extracted text) | **{fmt(p['evidence_text_coverage'])}** |",
         f"| Page attribution (gold quotes found on their labelled page) | {fmt(p['page_attribution'])} |",
         f"| Title extracted correctly | {'yes' if m['title_ok'] else 'no'} (got `{m['extracted']['title']}`, source: {m['extracted']['sources'].get('title')}) |",
         f"| Version extracted correctly | {'yes' if m['version_ok'] else 'no'} (got `{m['extracted']['version']}`) |",
         f"| Effective date extracted correctly | {'yes' if m['effective_date_ok'] else 'no'} (got `{m['extracted']['effective_date']}`) |", ""]
    L += ["## Chunking\n",
          "| max words / overlap | chunks | words min/med/max | **evidence integrity** | clause text preserved | "
          "single-chunk answerable | clause attr. | section attr. | page attr. | no section id | boilerplate rate | "
          "spurious clause ids |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        c = r["metrics"]
        w = c["words"]
        L.append(f"| {r['max_words']} / {r['overlap']} | {c['n_chunks']} | {w['min']}/{w['median']}/{w['max']} | "
                 f"**{fmt(c['evidence_integrity'])}** | {fmt(c['clause_text_preserved'])} | "
                 f"{fmt(c['single_chunk_answerable'])} | {fmt(c['clause_attribution'])} | "
                 f"{fmt(c['section_attribution'])} | {fmt(c['page_attribution'])} | {fmt(c['chunks_without_section_id'])} | "
                 f"{fmt(c['boilerplate_rate'])} | {', '.join(c['spurious_clause_ids']) or '–'} |")
    base = runs[0]["metrics"]
    L += ["", f"### Details for {runs[0]['max_words']} / {runs[0]['overlap']}\n"]
    if base["split_quotes"]:
        L.append("Gold quotes not contained in any single chunk:\n")
        L += [f"- `{q}`" for q in base["split_quotes"]]
        L.append("")
    if base["clauses_lost_to_headings"]:
        L.append("Clauses whose first line was taken as a section heading, so their opening words are missing from "
                 f"the chunk text the LLM reads: {', '.join(base['clauses_lost_to_headings'])}\n")
    bad = [r for r in base["clause_rows"] if not (r["clause_ok"] and r["section_ok"])]
    if bad:
        L += ["Clauses with wrong clause or section attribution:\n", "| Clause | Chunk | clause id ok | section id ok | got section |", "|---|---|---|---|---|"]
        L += [f"| {r['clause']} | {r['chunk']} | {'✅' if r['clause_ok'] else '❌'} | {'✅' if r['section_ok'] else '❌'} | "
              f"{r['got_section'] or '–'} `{(r['got_section_title'] or '')[:50]}` |" for r in bad]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(HERE / "dataset.json"))
    ap.add_argument("--sweep", help="comma-separated CHUNK_MAX_WORDS values to compare, e.g. 120,180,250")
    ap.add_argument("--overlap", type=int, default=settings.chunk_overlap_words)
    ap.add_argument("--out", default=str(HERE / "reports"))
    a = ap.parse_args()
    ds = load_dataset(a.dataset)
    pdf = HERE / ds["document"]["file"]
    parsed = parse_file(pdf)
    sizes = [int(x) for x in a.sweep.split(",")] if a.sweep else [settings.chunk_max_words]
    runs = [{"max_words": s, "overlap": a.overlap,
             "metrics": eval_chunking(ds, chunk_document(parsed.lines, extract_metadata(parsed, pdf.name).title, s, a.overlap))}
            for s in sizes]
    res = {"file": ds["document"]["file"], "parsing": eval_parsing(ds, parsed, pdf.name), "chunking": runs}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ingestion.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_report(out / "ingestion.md", res)
    p = res["parsing"]
    print(f"parsing: coverage={fmt(p['evidence_text_coverage'])} page_attr={fmt(p['page_attribution'])} "
          f"title_ok={p['metadata']['title_ok']} version_ok={p['metadata']['version_ok']} date_ok={p['metadata']['effective_date_ok']}")
    for r in runs:
        c = r["metrics"]
        print(f"chunking max_words={r['max_words']}: chunks={c['n_chunks']} integrity={fmt(c['evidence_integrity'])} "
              f"single_chunk={fmt(c['single_chunk_answerable'])} clause_attr={fmt(c['clause_attribution'])} "
              f"section_attr={fmt(c['section_attribution'])} boilerplate={fmt(c['boilerplate_rate'])}")
    print(f"-> {out / 'ingestion.md'}")


if __name__ == "__main__":
    main()
