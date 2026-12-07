"""FR-09 evaluation harness. Writes eval/report.md + eval/results.json.

Usage:
  python eval/run_eval.py                 # isolated: temporary API on :8100 loaded with eval/corpus (needs vLLM up)
  python eval/run_eval.py --api URL       # against an already running instance that holds the eval corpus

Metrics
  Retrieval relevance : hit@k, recall@k, precision@k, MRR over (document title, section[, version]) of the raw ranked
                        candidates (before the relevance gate), for questions that have labelled evidence.
  Citation correctness: precision = cited passages that are labelled relevant (incl. 'also_relevant', e.g. the other
                        version's clause the answer must show); recall = 'relevant' sections cited.
  Grounded accuracy   : answer given AND all required facts present AND no forbidden strings AND every outdated value
                        in a main-answer claim is explicitly marked as superseded/draft.
  Different answers   : for questions whose answer differs between versions/documents, every expected
  surfaced              document+version appears as a position in the answer's comparison.
  Claim groundedness  : share of model claims that passed the citation/number/lexical verifier.
  Abstention          : precision / recall / F1 of abstaining on questions that should be abstained on,
                        plus false-abstention rate on answerable questions.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import httpx

ABSTAIN = {"insufficient_evidence", "needs_clarification"}
STALE_MARK = re.compile(r"supersed|previous|earlier|older|outdated|draft|former|v1\.0|version 1|not approved|proposed", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower())


def _match(item: dict, rel: dict) -> bool:
    if _norm(item.get("title")) != _norm(rel["title"]):
        return False
    if rel.get("section") and str(item.get("section_id")) != rel["section"]:
        return False
    if rel.get("version") and (item.get("version") or "") != rel["version"]:
        return False
    return True


def score_case(case: dict, resp: dict) -> dict:
    status = resp["status"]
    abstained = status in ABSTAIN
    answer = resp.get("answer") or ""
    text = _norm(answer)
    rel = case.get("relevant") or []
    flags = resp.get("flags", {})
    r: dict = {"id": case["id"], "category": case["category"], "question": case["question"],
               "status": status, "answer": answer, "latency_ms": resp.get("latency_ms"),
               "citations": [f"{c['title']} {c['version_label']} {c['location']}" for c in resp.get("citations", [])],
               "comparisons": resp.get("comparisons", []),
               "flags": sorted(k for k in flags if not k.startswith("dropped"))}

    cands = resp.get("candidates") or []
    if rel:
        ranks = [i + 1 for i, c in enumerate(cands) if any(_match(c, x) for x in rel)]
        found = [x for x in rel if any(_match(c, x) for c in cands)]
        r["retrieval"] = {"hit": bool(ranks), "recall": len(found) / len(rel), "rr": 1 / ranks[0] if ranks else 0.0,
                          "precision": len(ranks) / max(1, len(cands))}

    cites = resp.get("citations", [])
    if rel and cites:
        # also_relevant: e.g. the other version's clause, which the answer must show but retrieval need not rank
        good = [c for c in cites if any(_match(c, x) for x in rel + case.get("also_relevant", []))]
        cited_rel = [x for x in rel if any(_match(c, x) for c in cites)]
        r["citation"] = {"precision": len(good) / len(cites), "recall": len(cited_rel) / len(rel)}

    r["claims_kept"] = len(resp.get("claims", []))
    r["claims_dropped"] = len(flags.get("dropped_unsupported_claims", []))
    r["dropped"] = flags.get("dropped_unsupported_claims", []) + flags.get("dropped_comparison_positions", [])

    forbidden_hit = [s for s in case.get("must_not_include", []) if s.lower() in text]
    missing = [g for g in case.get("must_include", []) if not any(alt.lower() in text for alt in g)]
    stale_unmarked = [term for claim in resp.get("claims", []) for term in case.get("outdated_terms", [])
                      if term.lower() in claim["statement"].lower() and not STALE_MARK.search(claim["statement"])]
    r["missing_facts"], r["stale_unmarked"], r["forbidden_hit"] = missing, stale_unmarked, forbidden_hit
    if case.get("expect_flag"):
        r["expected_flag_present"] = case["expect_flag"] in flags

    # different answers in different versions/documents must be shown side by side
    if case.get("expect_comparison"):
        shown = {f"{p['title']} {p['version_label']}" for c in resp.get("comparisons", []) for p in c["positions"]}
        r["comparison_missing"] = [x for x in case["expect_comparison"] if x not in shown]
        r["comparison_ok"] = not r["comparison_missing"]
        r["comparison_origin"] = sorted({c.get("origin", "model") for c in resp.get("comparisons", [])})

    exp = case["expected"]
    if exp == "answer":
        ok = not abstained and status != "error" and not missing and not forbidden_hit and not stale_unmarked
    elif exp == "abstain":
        ok = abstained and not forbidden_hit
    elif exp == "answer_or_clarify":
        ok = status == "needs_clarification" or (not abstained and status != "error" and not missing)
    else:  # abstain_or_answer
        ok = status != "error" and not forbidden_hit
    if case.get("expect_flag") and not r.get("expected_flag_present"):
        ok = False
    if case.get("expect_status") and status != case["expect_status"]:
        ok = False
    if case.get("expect_comparison") and not r["comparison_ok"] and exp != "answer_or_clarify":
        ok = False
    if case.get("expect_comparison") and exp == "answer_or_clarify" and status != "needs_clarification" and not r["comparison_ok"]:
        ok = False
    r["correct"] = bool(ok)
    r["should_abstain"] = exp == "abstain"
    r["should_answer"] = exp == "answer"
    r["expect_status"] = case.get("expect_status")
    r["abstained"] = abstained
    return r


def aggregate(rows: list[dict]) -> dict:
    def mean(xs):
        return round(statistics.mean(xs), 3) if xs else None

    ret = [r["retrieval"] for r in rows if "retrieval" in r]
    cit = [r["citation"] for r in rows if "citation" in r]
    sa = [r for r in rows if r["should_abstain"]]
    tp = sum(r["abstained"] for r in sa)
    abst_all = sum(r["abstained"] for r in rows if r["should_abstain"] or r["should_answer"])
    prec = tp / abst_all if abst_all else None
    rec = tp / len(sa) if sa else None
    f1 = (2 * prec * rec / (prec + rec)) if prec and rec else 0.0
    ans = [r for r in rows if r["should_answer"]]
    cmp_rows = [r for r in rows if "comparison_ok" in r]
    kept = sum(r["claims_kept"] for r in rows)
    dropped = sum(r["claims_dropped"] for r in rows)
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    by_cat: dict[str, list] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["correct"])
    return {
        "n_questions": len(rows),
        "overall_accuracy": mean([float(r["correct"]) for r in rows]),
        "accuracy_by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())},
        "retrieval": {"n": len(ret), "hit@k": mean([float(x["hit"]) for x in ret]), "recall@k": mean([x["recall"] for x in ret]),
                      "precision@k": mean([x["precision"] for x in ret]), "MRR": mean([x["rr"] for x in ret])},
        "citation": {"n_answers_with_citations": len(cit), "precision": mean([x["precision"] for x in cit]),
                     "recall": mean([x["recall"] for x in cit])},
        "grounded_answer_accuracy": mean([float(r["correct"]) for r in ans]),
        "different_answers_surfaced": {"n": len(cmp_rows), "rate": mean([float(r["comparison_ok"]) for r in cmp_rows]),
                                       "by_model": sum(1 for r in cmp_rows if r["comparison_ok"] and "model" in r["comparison_origin"]),
                                       "by_fallback_only": sum(1 for r in cmp_rows if r["comparison_ok"] and "model" not in r["comparison_origin"])},
        "claim_groundedness": round(kept / (kept + dropped), 3) if kept + dropped else None,
        "claims": {"kept": kept, "dropped_by_verifier": dropped},
        "abstention": {"should_abstain": len(sa), "abstained_correctly": tp, "precision": prec and round(prec, 3),
                       "recall": rec and round(rec, 3), "f1": round(f1, 3),
                       "false_abstention_rate": mean([float(r["abstained"]) for r in ans])},
        "latency_ms": {"p50": int(statistics.median(lat)) if lat else None,
                       "p95": int(sorted(lat)[max(0, int(len(lat) * 0.95) - 1)]) if lat else None},
    }


def write_report(out_dir: Path, summary: dict, rows: list[dict], health: dict):
    s = summary
    L = ["# Evaluation report\n",
         f"Generated {datetime.now().isoformat(timespec='seconds')} on the synthetic evaluation corpus (`eval/corpus`, "
         f"{health.get('documents')} documents / {health.get('chunks_indexed')} chunks, isolated instance) with "
         f"`{health.get('embed_model')}` ({health.get('embed_backend')}) + `{health.get('llm_model')}` ({health.get('llm_backend')}).\n",
         "## Summary\n", "| Metric | Value |", "|---|---|",
         f"| Questions | {s['n_questions']} |",
         f"| Overall accuracy (all checks passed) | {s['overall_accuracy']} |",
         f"| Retrieval hit@k / recall@k / MRR (n={s['retrieval']['n']}) | {s['retrieval']['hit@k']} / {s['retrieval']['recall@k']} / {s['retrieval']['MRR']} |",
         f"| Retrieval precision@k | {s['retrieval']['precision@k']} |",
         f"| Citation precision / recall (n={s['citation']['n_answers_with_citations']}) | {s['citation']['precision']} / {s['citation']['recall']} |",
         f"| Grounded-answer accuracy (answerable questions) | {s['grounded_answer_accuracy']} |",
         f"| Different answers across versions/documents surfaced (n={s['different_answers_surfaced']['n']}) | {s['different_answers_surfaced']['rate']} "
         f"(by the model: {s['different_answers_surfaced']['by_model']}, by a verbatim fallback only: {s['different_answers_surfaced']['by_fallback_only']}) |",
         f"| Claim groundedness (claims passing verifier) | {s['claim_groundedness']} ({s['claims']['kept']} kept, {s['claims']['dropped_by_verifier']} dropped) |",
         f"| Abstention precision / recall / F1 | {s['abstention']['precision']} / {s['abstention']['recall']} / {s['abstention']['f1']} |",
         f"| False-abstention rate (answerable) | {s['abstention']['false_abstention_rate']} |",
         f"| Latency p50 / p95 (ms) | {s['latency_ms']['p50']} / {s['latency_ms']['p95']} |", "",
         "Accuracy by category: " + ", ".join(f"{k} {v}" for k, v in s["accuracy_by_category"].items()), "",
         "## Per-question results\n", "| ID | Question | Status | Correct | Answer (truncated) | Citations |", "|---|---|---|---|---|---|"]
    for r in rows:
        ans = r["answer"].replace("\n", " ").replace("|", "/")
        ans = ans[:260] + ("…" if len(ans) > 260 else "")
        L.append(f"| {r['id']} | {r['question']} | {r['status']} | {'✅' if r['correct'] else '❌'} | {ans} | {'; '.join(r['citations'])[:220]} |")
    fails = [r for r in rows if not r["correct"]]
    L += ["", "## Failure analysis\n"]
    if not fails:
        L.append("No failing questions in this run.")
    for r in fails:
        why = []
        if r["missing_facts"]:
            why.append(f"missing required facts {r['missing_facts']}")
        if r["stale_unmarked"]:
            why.append(f"outdated value(s) {r['stale_unmarked']} stated in the main answer without a superseded/draft marker")
        if r["forbidden_hit"]:
            why.append(f"contains {r['forbidden_hit']}")
        if r.get("comparison_missing"):
            why.append(f"comparison does not show {r['comparison_missing']}")
        if r["should_abstain"] and not r["abstained"]:
            why.append("answered an unanswerable question")
        if r["should_answer"] and r["abstained"]:
            why.append("abstained on an answerable question" + (" (relevant passage not retrieved)" if not r.get("retrieval", {}).get("hit", True) else ""))
        if r.get("expected_flag_present") is False:
            why.append("expected version flag missing")
        if r["status"] == "error":
            why.append("model/server error")
        if r.get("expect_status") and r["status"] != r["expect_status"]:
            why.append(f"expected status {r['expect_status']}")
        L.append(f"- **{r['id']}** ({r['category']}): {'; '.join(why) or 'see answer'}")
    (out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def run(api: str, cases: list[dict], out_dir: Path):
    rows = []
    with httpx.Client(base_url=api, timeout=900) as c:
        health = c.get("/health").json()
        health.pop("vector_store", None)  # machine-specific temp path; not useful in a committed report
        for case in cases:
            t = time.time()
            resp = c.post("/query", json={"question": case["question"]})
            resp.raise_for_status()
            row = score_case(case, resp.json())
            rows.append(row)
            print(f"{case['id']:4s} {'OK ' if row['correct'] else 'BAD'} {row['status']:22s} {time.time() - t:5.1f}s  {row['answer'][:100]!r}", flush=True)
    summary = aggregate(rows)
    (out_dir / "results.json").write_text(json.dumps({"summary": summary, "health": health, "rows": rows}, indent=2))
    write_report(out_dir, summary, rows, health)
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", help="use an already running instance (must hold exactly the eval corpus)")
    ap.add_argument("--port", type=int, default=8100, help="port for the isolated eval instance")
    ap.add_argument("--out", default=str(Path(__file__).parent))
    ap.add_argument("--set", default=str(Path(__file__).parent / "eval_set.json"))
    a = ap.parse_args()
    cases = json.loads(Path(a.set).read_text())
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.api:
        ctx = nullcontext(a.api)
    else:
        from isolated import isolated_api

        ctx = isolated_api(a.port)
    with ctx as url:
        run(url, cases, out_dir)


if __name__ == "__main__":
    main()
