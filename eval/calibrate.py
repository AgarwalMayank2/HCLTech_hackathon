"""Relevance-gate calibration: print the best retrieval score for answerable vs. unanswerable eval questions.

Usage: python eval/calibrate.py [--api URL]      (default: isolated instance loaded with eval/corpus)
Pick MIN_RELEVANCE between the highest 'abstain' score and the lowest 'answer' score. The LLM + verifier are a
second abstention stage, so the gate only needs to remove clearly off-topic questions."""
import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))

ap = argparse.ArgumentParser()
ap.add_argument("--api")
ap.add_argument("--port", type=int, default=8100)
a = ap.parse_args()
cases = json.loads((Path(__file__).parent / "eval_set.json").read_text())
if a.api:
    ctx = nullcontext(a.api)
else:
    from isolated import isolated_api

    ctx = isolated_api(a.port)
rows = []
with ctx as url, httpx.Client(base_url=url, timeout=600) as c:
    for case in cases:
        r = c.post("/query", json={"question": case["question"]}).json()
        cands = r.get("candidates") or []
        best = r["flags"].get("best_score", max((c["score"] for c in cands), default=0.0))
        top = f"{cands[0]['title']} §{cands[0]['section_id']}" if cands else "-"
        rows.append((case["expected"], best, case["id"], top))
for exp, best, cid, top in sorted(rows, key=lambda x: -x[1]):
    print(f"{best:.3f}  {exp:18s} {cid:4s} {top}")
ans = [b for e, b, *_ in rows if e == "answer"]
abst = [b for e, b, *_ in rows if e == "abstain"]
print(f"\nanswerable: min={min(ans):.3f}  unanswerable: max={max(abst):.3f}")
