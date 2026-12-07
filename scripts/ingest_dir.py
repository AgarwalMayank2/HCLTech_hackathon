"""Upload every supported document in a folder to the running API.

Usage: python scripts/ingest_dir.py DIR [--api http://127.0.0.1:8000]

Files are uploaded in name order. Metadata (title, version, effective date, status) is read from each document's
header; anything missing is recorded as unknown and can be set later with Edit in the UI or PATCH /documents/{id}."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


def ingest_dir(directory: Path, api: str, quiet: bool = False) -> int:
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not files:
        print(f"No PDF/DOCX/TXT/MD files in {directory}")
        return 1
    failures = 0
    with httpx.Client(base_url=api, timeout=900) as c:
        for p in files:
            with p.open("rb") as fh:
                r = c.post("/documents", files={"files": (p.name, fh)})
            r.raise_for_status()
            for res in r.json()["results"]:
                if not res["ok"]:
                    failures += 1
                    print(f"FAILED {res['filename']}: {res['error']}")
                    continue
                d = res["doc"]
                if not quiet:
                    print(f"{'dup ' if res['duplicate'] else 'ok  '} {res['filename']:42s} {d['title']} {d['version_label']} "
                          f"[{d['version_tag']}] chunks={d['num_chunks']}")
                    for w in res["warnings"]:
                        print("       !", w)
    return 1 if failures else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    if not a.dir.is_dir():
        sys.exit(f"Not a directory: {a.dir}")
    sys.exit(ingest_dir(a.dir, a.api))
