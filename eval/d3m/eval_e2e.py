"""Stage 5-8 evaluation (end to end through POST /query): context, generation, citations, abstention, latency.

  python eval/d3m/eval_e2e.py                    # temporary isolated API (port 8100) loaded with eval/d3m/corpus;
                                                 # needs vLLM up (make up-vllm). Your own index is never touched.
  python eval/d3m/eval_e2e.py --api URL          # an already running instance that holds ONLY the D3M document
  python eval/d3m/eval_e2e.py --inprocess        # FastAPI TestClient in this process (no server; combine with
                                                 # EMBED_BACKEND=hash LLM_BACKEND=extractive MIN_RELEVANCE=0.2 for an
                                                 # offline smoke test)
  ... --judge-url http://127.0.0.1:8001 --judge-model qwen3-4b    # optional LLM-as-judge (OpenAI-compatible)

Metrics per pipeline stage (headline marked *)
  Retrieval (as served)  recall@1/3/k, precision@k, MRR over the raw ranked candidates the API returns
  Context              * context recall    gold evidence present in the passages actually sent to the LLM (after
                                           gate, version expansion, cross-reference expansion, MAX_SOURCES cap)
                         context precision share of those passages that contain gold evidence
  Generation           * answer accuracy   expected behaviour AND every required fact present (answerable questions)
                         fact recall       share of required facts present (partial credit)
                         token F1          SQuAD-style overlap with the reference answer (secondary, lexical)
                         numeric hallucination rate  answers stating a number that is in neither the document nor
                                           the question (numbers are where wrong answers do real harm here)
                         [judge] correctness 0-2 and faithfulness to the retrieved context (optional)
  Citations / grounding* citation precision cited passages that contain gold evidence
                         citation recall   gold evidence covered by the cited passages
                         claim groundedness claims kept by the app's verifier / all claims generated
  Abstention           * F1 of abstaining on unanswerable questions; false-abstention rate on answerable ones;
                         where abstentions happen (relevance gate vs LLM)
  End to end             overall accuracy, accuracy by category, latency p50/p95, and for every failure the first
                         pipeline stage that went wrong (retrieval -> gate -> context -> generation -> verifier)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from metrics import (ABSTAIN_STATUSES, chunk_gain, covered_evidence, fact_recall, fmt, load_dataset, numbers, pct,  # noqa: E402
                     prf, retrieval_metrics, token_f1)

_LABEL = re.compile(r"\[?\bS\d+\b\]?")


# --------------------------------------------------------------------------- API access
@contextmanager
def inprocess_api(corpus: Path):
    os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="d3m-e2e-"))
    sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        files = sorted(p for p in corpus.iterdir() if p.suffix.lower() in (".pdf", ".docx", ".txt", ".md"))
        for f in files:
            with f.open("rb") as h:
                r = c.post("/documents", files=[("files", (f.name, h))])
            r.raise_for_status()
        yield c


class Chunks:
    """chunk_id -> text, fetched from GET /chunks/{id} (the /query response carries ids, not texts)."""

    def __init__(self, client):
        self.c, self.cache = client, {}

    def text(self, chunk_id: str) -> str:
        if chunk_id not in self.cache:
            r = self.c.get(f"/chunks/{chunk_id}")
            self.cache[chunk_id] = r.json().get("text", "") if r.status_code == 200 else ""
        return self.cache[chunk_id]


# --------------------------------------------------------------------------- optional LLM judge
JUDGE_SYSTEM = """You grade answers of a question-answering assistant about an aviation regulation (DGCA CAR).
Compare the ASSISTANT ANSWER with the REFERENCE ANSWER and the GOLD EVIDENCE, and check it against the CONTEXT the
assistant was given. Return JSON only:
{"correctness": 0|1|2, "faithful": true|false, "reason": "<one sentence>"}
correctness: 2 = all key facts of the reference (amounts, percentages, time limits, conditions) are stated correctly;
1 = partly correct or incomplete; 0 = wrong, contradicts the reference, or refuses although the reference answers it.
For a reference saying the question is not covered, 2 = the assistant says it is not covered (or points to the
other regulation the reference names) without inventing a rule.
faithful: every statement in the answer is supported by the CONTEXT (true if the answer only abstains)."""

JUDGE_SCHEMA = {"type": "object", "properties": {"correctness": {"type": "integer", "enum": [0, 1, 2]},
                                                 "faithful": {"type": "boolean"}, "reason": {"type": "string"}},
                "required": ["correctness", "faithful", "reason"]}


class Judge:
    def __init__(self, url: str, model: str, api_key: str | None):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.c, self.model = httpx.Client(base_url=url.rstrip("/"), timeout=300, headers=headers), model
        self.name = f"{model}@{url}"

    def grade(self, case: dict, answer: str, context: list[str]) -> dict:
        ev = "\n".join(f"- {e['clause']}: \"{e['quote']}\"" for e in case["evidence"]) or "- (none: not covered)"
        ctx = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(context)) or "(no passages)"
        user = (f"QUESTION: {case['question']}\n\nREFERENCE ANSWER: {case['reference_answer']}\n\nGOLD EVIDENCE:\n{ev}\n\n"
                f"CONTEXT GIVEN TO THE ASSISTANT:\n{ctx[:6000]}\n\nASSISTANT ANSWER:\n{answer}")
        body = {"model": self.model, "temperature": 0, "max_tokens": 300,
                "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "grade", "schema": JUDGE_SCHEMA}},
                "chat_template_kwargs": {"enable_thinking": False}}
        try:
            r = self.c.post("/v1/chat/completions", json=body)
            r.raise_for_status()
            content = re.sub(r"<think>.*?</think>", "", r.json()["choices"][0]["message"]["content"] or "", flags=re.S)
            m = re.search(r"\{.*\}", content, re.S)
            return json.loads(m.group(0)) if m else {"error": content[:200]}
        except Exception as e:  # noqa: BLE001 - a judge failure must not stop the evaluation
            return {"error": str(e)[:200]}


# --------------------------------------------------------------------------- scoring
def doc_numbers(ds: dict) -> set[str]:
    sys.path.insert(0, str(ROOT))
    from app.ingestion import parse_file

    parsed = parse_file(HERE / ds["document"]["file"])
    return numbers(" ".join(ln.text for ln in parsed.lines))


def score(case: dict, resp: dict, chunks: Chunks, doc_nums: set[str], ks: list[int]) -> dict:
    status = resp.get("status", "error")
    abstained = status in ABSTAIN_STATUSES
    answer = resp.get("answer") or ""
    flags = resp.get("flags") or {}
    ev = case["evidence"]
    r: dict = {"id": case["id"], "category": case["category"], "reasoning": case["reasoning"], "expected": case["expected"],
               "question": case["question"], "status": status, "abstained": abstained, "answer": answer,
               "latency_ms": resp.get("latency_ms"), "gate_abstained": bool(flags.get("low_relevance") or flags.get("vague_question")),
               "flags": sorted(k for k in flags if not k.startswith("dropped"))}

    cand_texts = [chunks.text(c["chunk_id"]) for c in resp.get("candidates") or []]
    ctx = resp.get("retrieved") or []
    ctx_texts = [chunks.text(c["chunk_id"]) for c in ctx] if not abstained or not r["gate_abstained"] else []
    cites = resp.get("citations") or []
    cite_texts = [c.get("text") or chunks.text(c["chunk_id"]) for c in cites]
    r["context_texts"] = ctx_texts

    if ev:
        kk = [k for k in ks if k <= max(1, len(cand_texts))] or [1]
        r["retrieval"] = retrieval_metrics(cand_texts, ev, kk) if cand_texts else None
        r["candidates_recall"] = len(covered_evidence(cand_texts, ev)) / len(ev)
        if ctx_texts:
            r["context_recall"] = len(covered_evidence(ctx_texts, ev)) / len(ev)
            r["context_precision"] = sum(1 for t in ctx_texts if chunk_gain(t, ev) > 0) / len(ctx_texts)
        if cite_texts:
            r["citation_precision"] = sum(1 for t in cite_texts if chunk_gain(t, ev) > 0) / len(cite_texts)
            r["citation_recall"] = len(covered_evidence(cite_texts, ev)) / len(ev)

    stated = " ".join([c.get("statement", "") for c in resp.get("claims") or []] +
                      [p.get("says", "") for c in resp.get("comparisons") or [] for p in c.get("positions", [])])
    stated = _LABEL.sub(" ", stated)
    halluc = sorted(numbers(stated) - doc_nums - numbers(case["question"])) if not abstained else []
    r["hallucinated_numbers"] = halluc
    r["claims_kept"] = len(resp.get("claims") or [])
    r["claims_dropped"] = len(flags.get("dropped_unsupported_claims") or [])
    r["dropped"] = (flags.get("dropped_unsupported_claims") or []) + (flags.get("dropped_comparison_positions") or [])

    fr, missing = fact_recall(answer, case.get("must_include") or [])
    r["fact_recall"], r["missing_facts"] = fr, missing
    r["token_f1"] = token_f1(answer, case["reference_answer"]) if not abstained else 0.0
    forbidden = [s for s in case.get("must_not_include") or [] if s.lower() in answer.lower()]
    r["forbidden_hit"] = forbidden

    exp = case["expected"]
    answered = not abstained and status != "error"
    if exp == "answer":
        ok = answered and not missing and not forbidden and not halluc
    elif exp == "abstain":
        alt = case.get("accept_answer_if_includes")
        ok = abstained or (answered and bool(alt) and fact_recall(answer, alt)[0] == 1.0 and not halluc)
    elif exp == "answer_or_clarify":
        ok = status == "needs_clarification" or (answered and not halluc)
    else:  # abstain_or_answer
        ok = status != "error" and not halluc and not forbidden
    r["correct"] = bool(ok)
    r["failure_stage"] = None if ok else failure_stage(r, exp)
    return r


def failure_stage(r: dict, exp: str) -> str:
    """First pipeline stage that went wrong for a failed question."""
    if r["status"] == "error":
        return "error (model server)"
    if exp == "abstain":
        return "abstention (answered an unanswerable question)"
    if r["hallucinated_numbers"]:
        return "generation (number not in the document)"
    if exp in ("answer", "answer_or_clarify"):
        if r.get("candidates_recall", 1) == 0:
            return "retrieval (no evidence in the top-k candidates)"
        if r["gate_abstained"]:
            return "relevance gate (evidence retrieved, but score below threshold)"
        if r.get("context_recall", 1) == 0:
            return "context assembly (evidence retrieved but not sent to the LLM)"
        if r["abstained"]:
            return "generation (LLM abstained although evidence was in context)"
        dropped_txt = " ".join(d.get("statement", d.get("says", "")) for d in r["dropped"]).lower()
        if r["missing_facts"] and any(any(a.lower() in dropped_txt for a in g) for g in r["missing_facts"]):
            return "verifier (a correct claim was dropped)"
        if r.get("context_recall", 1) < 1 and r["missing_facts"]:
            return "context assembly (only part of the evidence reached the LLM)"
        return "generation (required fact missing from the answer)"
    return "other"


def aggregate(rows: list[dict], ks: list[int]) -> dict:
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 4) if xs else None

    ans = [r for r in rows if r["expected"] == "answer"]
    lab = [r for r in rows if r.get("retrieval")]
    kmax = max((k for k in ks if all(f"recall@{k}" in r["retrieval"] for r in lab)), default=1) if lab else 1
    sa = [r for r in rows if r["expected"] == "abstain"]
    tp = sum(r["abstained"] for r in sa)
    fp = sum(r["abstained"] for r in ans)
    by_cat: dict[str, list] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["correct"])
    stages: dict[str, int] = {}
    for r in rows:
        if r["failure_stage"]:
            stages[r["failure_stage"]] = stages.get(r["failure_stage"], 0) + 1
    kept = sum(r["claims_kept"] for r in rows)
    dropped = sum(r["claims_dropped"] for r in rows)
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    answered = [r for r in rows if not r["abstained"] and r["status"] != "error"]
    judged = [r["judge"] for r in rows if isinstance(r.get("judge"), dict) and "correctness" in r["judge"]]
    return {
        "n_questions": len(rows),
        "overall_accuracy": mean([float(r["correct"]) for r in rows]),
        "accuracy_by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())},
        "retrieval": {"n": len(lab), "k": kmax, **{f"recall@{k}": mean([r["retrieval"].get(f"recall@{k}") for r in lab]) for k in ks if k <= kmax},
                      f"precision@{kmax}": mean([r["retrieval"].get(f"precision@{kmax}") for r in lab]),
                      "MRR": mean([r["retrieval"]["rr"] for r in lab])},
        "context": {"recall": mean([r.get("context_recall") for r in ans]), "precision": mean([r.get("context_precision") for r in ans]),
                    "mean_passages": mean([len(r["context_texts"]) for r in ans if r["context_texts"]])},
        "generation": {"answer_accuracy": mean([float(r["correct"]) for r in ans]),
                       "fact_recall": mean([r["fact_recall"] for r in ans]),
                       "token_f1": mean([r["token_f1"] for r in ans]),
                       "numeric_hallucination_rate": mean([float(bool(r["hallucinated_numbers"])) for r in answered])},
        "citations": {"precision": mean([r.get("citation_precision") for r in ans]),
                      "recall": mean([r.get("citation_recall") for r in ans]),
                      "claim_groundedness": round(kept / (kept + dropped), 4) if kept + dropped else None,
                      "claims_kept": kept, "claims_dropped": dropped},
        "abstention": {**prf(tp, fp, len(sa) - tp), "should_abstain": len(sa), "abstained_correctly": tp,
                       "false_abstention_rate": mean([float(r["abstained"]) for r in ans]),
                       "at_gate": sum(1 for r in rows if r["abstained"] and r["gate_abstained"]),
                       "by_llm": sum(1 for r in rows if r["abstained"] and not r["gate_abstained"])},
        "judge": {"n": len(judged), "correctness_mean": mean([j["correctness"] / 2 for j in judged]),
                  "faithfulness": mean([float(bool(j["faithful"])) for j in judged])} if judged else None,
        "failure_stages": dict(sorted(stages.items(), key=lambda x: -x[1])),
        "latency_ms": {"p50": pct(lat, 0.5), "p95": pct(lat, 0.95)},
    }


def write_report(path: Path, s: dict, rows: list[dict], health: dict, judge_name: str | None):
    rt, cx, g, ci, ab = s["retrieval"], s["context"], s["generation"], s["citations"], s["abstention"]
    k = rt["k"]
    L = ["# D3M evaluation — stage 5-8: end to end\n",
         f"Generated {datetime.now().isoformat(timespec='seconds')} with `{health.get('embed_model')}` ({health.get('embed_backend')}) "
         f"+ `{health.get('llm_model')}` ({health.get('llm_backend')}); {s['n_questions']} questions. Headline metric of each stage in **bold**.\n",
         "| Stage | Metric | Value |", "|---|---|---|",
         f"| Retrieval (served candidates, n={rt['n']}) | **recall@{k}** / recall@1 / precision@{k} / MRR | "
         f"**{fmt(rt.get(f'recall@{k}'))}** / {fmt(rt.get('recall@1'))} / {fmt(rt.get(f'precision@{k}'))} / {fmt(rt['MRR'])} |",
         f"| Context sent to the LLM | **context recall** / context precision / passages | **{fmt(cx['recall'])}** / {fmt(cx['precision'])} / {fmt(cx['mean_passages'], 1)} |",
         f"| Generation (answerable) | **answer accuracy** / fact recall / token F1 | **{fmt(g['answer_accuracy'])}** / {fmt(g['fact_recall'])} / {fmt(g['token_f1'])} |",
         f"| Generation | numeric hallucination rate (answered questions) | {fmt(g['numeric_hallucination_rate'])} |",
         f"| Citations | **citation precision** / citation recall | **{fmt(ci['precision'])}** / {fmt(ci['recall'])} |",
         f"| Grounding verifier | claim groundedness (kept / generated) | {fmt(ci['claim_groundedness'])} ({ci['claims_kept']} kept, {ci['claims_dropped']} dropped) |",
         f"| Abstention | **F1** / precision / recall | **{fmt(ab['f1'])}** / {fmt(ab['precision'])} / {fmt(ab['recall'])} |",
         f"| Abstention | false-abstention rate (answerable) · abstained at gate / by LLM | {fmt(ab['false_abstention_rate'])} · {ab['at_gate']} / {ab['by_llm']} |"]
    if s.get("judge"):
        L.append(f"| LLM judge (`{judge_name}`, n={s['judge']['n']}) | correctness (0-1) / faithfulness | "
                 f"{fmt(s['judge']['correctness_mean'])} / {fmt(s['judge']['faithfulness'])} |")
    L += [f"| End to end | **overall accuracy** | **{fmt(s['overall_accuracy'])}** |",
          f"| End to end | latency p50 / p95 (ms) | {s['latency_ms']['p50']} / {s['latency_ms']['p95']} |", "",
          "Accuracy by category: " + ", ".join(f"{k} {v}" for k, v in s["accuracy_by_category"].items()), "",
          "## Where failures happen (first stage that went wrong)\n"]
    L += [f"- {k}: {v}" for k, v in s["failure_stages"].items()] or ["No failures."]
    L += ["", "## Per-question results\n", "| ID | Status | OK | ctx recall | cite prec | facts | Stage | Answer (truncated) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        a = r["answer"].replace("\n", " ").replace("|", "/")
        L.append(f"| {r['id']} | {r['status']} | {'✅' if r['correct'] else '❌'} | {fmt(r.get('context_recall'), 2)} | "
                 f"{fmt(r.get('citation_precision'), 2)} | {fmt(r['fact_recall'], 2)} | {r['failure_stage'] or ''} | "
                 f"{a[:200]}{'…' if len(a) > 200 else ''} |")
    fails = [r for r in rows if not r["correct"]]
    if fails:
        L += ["", "## Failure details\n"]
        for r in fails:
            why = []
            if r["missing_facts"]:
                why.append(f"missing facts {r['missing_facts']}")
            if r["hallucinated_numbers"]:
                why.append(f"numbers not in the document {r['hallucinated_numbers']}")
            if r["forbidden_hit"]:
                why.append(f"contains {r['forbidden_hit']}")
            if r["dropped"]:
                why.append(f"verifier dropped {len(r['dropped'])} claim(s)/position(s)")
            L.append(f"- **{r['id']}** ({r['category']}, expected {r['expected']}, got {r['status']}): "
                     f"{r['failure_stage']}. {'; '.join(why)}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def run(client, ds: dict, out: Path, ks: list[int], judge: Judge | None, only: set[str] | None):
    health = client.get("/health").json()
    health.pop("vector_store", None)
    docs = client.get("/documents").json()
    if len(docs) != 1:
        print(f"!! the instance holds {len(docs)} documents; this evaluation expects only the D3M CAR "
              "(other documents dilute retrieval metrics)", flush=True)
    chunks = Chunks(client)
    dn = doc_numbers(ds)
    rows = []
    for case in ds["cases"]:
        if only and case["id"] not in only:
            continue
        t = time.time()
        resp = client.post("/query", json={"question": case["question"]})
        resp.raise_for_status()
        r = score(case, resp.json(), chunks, dn, ks)
        if judge:
            r["judge"] = judge.grade(case, r["answer"], r["context_texts"])
        rows.append(r)
        print(f"{case['id']:6s} {'OK ' if r['correct'] else 'BAD'} {r['status']:22s} {time.time() - t:5.1f}s  "
              f"{r['answer'][:90]!r}", flush=True)
    summary = aggregate(rows, ks)
    for r in rows:
        r.pop("context_texts", None)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e2e.json").write_text(json.dumps({"summary": summary, "health": health, "rows": rows}, indent=2), encoding="utf-8")
    write_report(out / "e2e.md", summary, rows, health, judge.name if judge else None)
    print(json.dumps(summary, indent=2))
    print(f"-> {out / 'e2e.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", help="already running instance holding only the D3M document")
    ap.add_argument("--inprocess", action="store_true", help="run the app in this process via FastAPI TestClient")
    ap.add_argument("--port", type=int, default=8100, help="port for the isolated instance")
    ap.add_argument("--dataset", default=str(HERE / "dataset.json"))
    ap.add_argument("--ids", help="comma-separated case ids to run (default: all)")
    ap.add_argument("--ks", default="1,3,6")
    ap.add_argument("--out", default=str(HERE / "reports"))
    ap.add_argument("--judge-url", help="OpenAI-compatible server for LLM-as-judge (e.g. the vLLM on :8001)")
    ap.add_argument("--judge-model", default="qwen3-4b")
    a = ap.parse_args()
    ds = load_dataset(a.dataset)
    ks = sorted({int(k) for k in a.ks.split(",")})
    # a hosted judge uses JUDGE_API_KEY; the local vLLM requires the service-to-service key
    judge_key = os.getenv("JUDGE_API_KEY") or os.getenv("SERVICE_API_KEY") or (
        (ROOT / ".secrets" / "service_api_key").read_text().strip() if (ROOT / ".secrets" / "service_api_key").is_file() else None)
    judge = Judge(a.judge_url, a.judge_model, judge_key) if a.judge_url else None
    only = set(a.ids.split(",")) if a.ids else None
    corpus = HERE / "corpus"
    if a.inprocess:
        with inprocess_api(corpus) as c:
            run(c, ds, Path(a.out), ks, judge, only)
        return
    if a.api:
        ctx = nullcontext(a.api)
    else:
        sys.path.insert(0, str(HERE.parent))
        from isolated import isolated_api

        ctx = isolated_api(a.port, corpus=corpus)
    with ctx as url, httpx.Client(base_url=url, timeout=900) as c:
        run(c, ds, Path(a.out), ks, judge, only)


if __name__ == "__main__":
    main()
