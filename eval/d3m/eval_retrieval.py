"""Stage 3-4 evaluation: dense retrieval and the relevance gate, on the D3M CAR document.

In-process and exhaustive: the PDF is parsed and chunked with the app's code, every chunk is embedded exactly as
app/indexing.py does ("{title} ({version}) - {section_path}\\n{text}") with the app's embedder (app/embeddings.py,
backend from EMBED_BACKEND), and every chunk is ranked for every question. Qdrant does exact cosine search on a
collection this small, so the ranking is the same as the deployed one. No vLLM / GPU needed.

  python eval/d3m/eval_retrieval.py                       # Qwen3-Embedding-0.6B (sentence-transformers, CPU)
  EMBED_BACKEND=hash python eval/d3m/eval_retrieval.py    # offline smoke test (hashed bag of words)
  python eval/d3m/eval_retrieval.py --chunk-sizes 120,180,250

Retrievers compared:
  app         the deployed pipeline itself: the PDF is ingested with app.indexing.ingest_file into a temporary
              embedded Qdrant and ranked with app.store.VectorStore.search (dense + BM25 sparse vectors, reciprocal
              rank fusion, current-version tie-break). The relevance gate is applied exactly as pipeline.ask does.
  dense       cosine ranking only (the app's retrieval before hybrid search was added)
  bm25        in-memory BM25 (k1=1.5) over the same chunks - lexical baseline
  hybrid_rrf  in-memory dense + BM25 fused with RRF k=60 (a generic approximation of hybrid search)

Metrics (k = 1, 3, 5, TOP_K, 10; headline marked *)
  * recall@k      share of gold evidence quotes contained in the top-k chunks (the LLM only sees the top-k)
    hit@k         a chunk with primary evidence is in the top k
    full@k        all primary evidence is in the top k (everything needed for a complete answer)
    precision@k   relevant chunks / k (bounded by the number of relevant chunks: usually 1-2 of k)
    MRR, nDCG@k   rank quality (nDCG uses graded relevance: 2 = answers the question, 1 = supporting clause)
    R-precision   precision at R = number of relevant chunks
  Relevance gate (MIN_RELEVANCE / RELATIVE_CUTOFF of app/config.py, applied to the dense scores)
  * AUROC         best-candidate score separates answerable from unanswerable questions
    pass rate     answerable questions that pass the gate (gate false rejects = 1 - pass rate)
    reject rate   unanswerable questions stopped at the gate
    post-gate context recall   evidence among the passages the gate keeps (what reaches the LLM)
    suggested threshold        maximises balanced accuracy on this set (calibration aid, not a tuned value)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
# Always a throwaway data folder + collection: the "app" retriever writes an index, and it must never touch the
# user's own storage even if DATA_DIR / QDRANT_URL are exported in the shell.
os.environ.update(DATA_DIR=tempfile.mkdtemp(prefix="d3m-eval-"), QDRANT_URL="", QDRANT_COLLECTION="d3m_eval")

from app.chunking import chunk_document  # noqa: E402
from app.config import settings  # noqa: E402
from app.embeddings import get_embedder, tokens  # noqa: E402
from app.ingestion import extract_metadata, parse_file  # noqa: E402
from metrics import auroc, fmt, load_dataset, mean_dicts, retrieval_metrics  # noqa: E402


# --------------------------------------------------------------------------- retrievers
def dot(a, b) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.toks = [tokens(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = statistics.mean(len(t) for t in self.toks) or 1.0
        df = Counter(w for t in self.toks for w in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.tf = [Counter(t) for t in self.toks]

    def scores(self, q: str) -> list[float]:
        qt = tokens(q)
        out = []
        for tf, t in zip(self.tf, self.toks):
            s = 0.0
            for w in qt:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(t) / self.avg))
            out.append(s)
        return out


def rank(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def rrf(*rankings: list[int], k: int = 60) -> list[int]:
    s: dict[int, float] = {}
    for r in rankings:
        for pos, i in enumerate(r):
            s[i] = s.get(i, 0.0) + 1.0 / (k + pos + 1)
    return sorted(s, key=lambda i: -s[i])


RETRIEVERS = ("app", "dense", "bm25", "hybrid_rrf")
LABELS = {"app": "**app** (deployed: dense + sparse, RRF, version tie-break)", "dense": "dense only",
          "bm25": "BM25 (in-memory)", "hybrid_rrf": "dense + BM25, RRF k=60 (in-memory)"}


# --------------------------------------------------------------------------- evaluation
def app_gate(hits) -> list:
    """The passages pipeline.ask keeps: fused order, cosine score >= MIN_RELEVANCE and >= best - RELATIVE_CUTOFF."""
    best = max((h.score for h in hits), default=0.0)
    return [h for h in hits if h.score >= settings.min_relevance and h.score >= best - settings.relative_cutoff][:settings.top_k]


def gate_keep(scores_sorted: list[float]) -> int:
    """How many top candidates the app's relevance gate keeps (pipeline.ask step 2)."""
    if not scores_sorted:
        return 0
    best = scores_sorted[0]
    kept = [s for s in scores_sorted if s >= settings.min_relevance and s >= best - settings.relative_cutoff]
    return min(len(kept), settings.top_k)


def run_config(ds: dict, max_words: int, ks: list[int], embedder) -> dict:
    pdf = HERE / ds["document"]["file"]
    parsed = parse_file(pdf)
    meta = extract_metadata(parsed, pdf.name)
    chunks = chunk_document(parsed.lines, meta.title, max_words, settings.chunk_overlap_words)
    vlabel = f"v{meta.version}" if meta.version else "unversioned (upload #1)"  # = versioning.version_label
    texts = [c.text for c in chunks]
    t0 = time.time()
    vecs = embedder.embed_documents([f"{meta.title} ({vlabel}) - {c.section_path}\n{c.text}" for c in chunks])
    embed_s = time.time() - t0
    bm25 = BM25([f"{c.section_path}\n{c.text}" for c in chunks])

    # the deployed pipeline: real ingestion (parse -> chunk -> dense + sparse vectors -> Qdrant) and real search
    from app.indexing import delete_document, ingest_file
    from app.store import vector_store

    saved = settings.chunk_max_words
    settings.chunk_max_words = max_words
    try:
        doc_id = ingest_file(pdf, pdf.name)["doc"]["doc_id"]
    finally:
        settings.chunk_max_words = saved
    vs = vector_store()

    rows = []
    t0 = time.time()
    for case in ds["cases"]:
        qv = embedder.embed_query(case["question"])
        dense_scores = [dot(qv, v) for v in vecs]
        dense = rank(dense_scores)
        lex = rank(bm25.scores(case["question"]))
        rankings = {"dense": dense, "bm25": lex, "hybrid_rrf": rrf(dense, lex)}
        app_hits = vs.search(qv, settings.candidate_k, question=case["question"])
        app_texts = [h.payload["text"] for h in app_hits]
        app_kept = [h.payload["text"] for h in app_gate(app_hits)]
        app_best = max((h.score for h in app_hits), default=0.0)
        sorted_scores = [dense_scores[i] for i in dense]
        n_keep = gate_keep(sorted_scores)
        row = {"id": case["id"], "category": case["category"], "reasoning": case["reasoning"],
               "expected": case["expected"], "best_score": sorted_scores[0], "gate_kept": n_keep,
               "app_best_score": app_best, "app_gate_kept": len(app_kept),
               "top_app": [{"score": round(h.score, 4), "fusion": round(h.fusion_score, 4), "dense_rank": h.dense_rank,
                            "sparse_rank": h.sparse_rank, "section": h.payload.get("section_path", ""),
                            "start": h.payload["text"][:70]} for h in app_hits[:3]],
               "top_dense": [{"chunk": i, "score": round(dense_scores[i], 4), "section": chunks[i].section_path,
                              "start": texts[i][:70]} for i in dense[:3]]}
        if case["evidence"]:
            row["app"] = retrieval_metrics(app_texts, case["evidence"], ks)
            for name, order in rankings.items():
                row[name] = retrieval_metrics([texts[i] for i in order], case["evidence"], ks)
            row["app_post_gate_recall"] = (retrieval_metrics(app_kept, case["evidence"], [len(app_kept)])
                                           [f"recall@{len(app_kept)}"] if app_kept else 0.0)
            kept_texts = [texts[i] for i in dense[:n_keep]]
            row["post_gate_recall"] = retrieval_metrics(kept_texts, case["evidence"], [max(1, n_keep)])[f"recall@{max(1, n_keep)}"] if n_keep else 0.0
        rows.append(row)
    query_s = (time.time() - t0) / max(1, len(ds["cases"]))
    delete_document(doc_id)  # the next chunk size re-ingests the same file

    labelled = [r for r in rows if "dense" in r]
    summary = {name: mean_dicts([r[name] for r in labelled]) for name in RETRIEVERS}
    by_reason: dict[str, list] = {}
    for r in labelled:
        by_reason.setdefault(r["reasoning"], []).append(r["app"])
    k_main = settings.top_k
    breakdown = {k: {"n": len(v), f"recall@{k_main}": round(statistics.mean(x[f"recall@{k_main}"] for x in v), 3),
                     "MRR": round(statistics.mean(x["rr"] for x in v), 3)} for k, v in sorted(by_reason.items())}

    pos = [r["best_score"] for r in rows if r["expected"] == "answer"]
    neg = [r["best_score"] for r in rows if r["expected"] == "abstain"]
    thr_candidates = sorted(set(pos + neg))
    best_thr, best_bal = None, -1.0
    for t in thr_candidates:
        bal = (sum(p >= t for p in pos) / len(pos) + sum(n < t for n in neg) / len(neg)) / 2 if pos and neg else 0
        if bal > best_bal:
            best_thr, best_bal = t, bal
    gate = {
        "min_relevance": settings.min_relevance, "relative_cutoff": settings.relative_cutoff, "top_k": settings.top_k,
        "auroc": auroc(pos, neg),
        "answerable_pass_rate": statistics.mean(p >= settings.min_relevance for p in pos) if pos else None,
        "unanswerable_reject_rate": statistics.mean(n < settings.min_relevance for n in neg) if neg else None,
        "post_gate_context_recall": statistics.mean(r["post_gate_recall"] for r in labelled if r["expected"] == "answer"),
        "answerable_best_score": {"min": min(pos), "median": statistics.median(pos)} if pos else None,
        "unanswerable_best_score": {"max": max(neg), "median": statistics.median(neg)} if neg else None,
        "suggested_threshold": best_thr, "suggested_threshold_balanced_accuracy": round(best_bal, 3),
        "gate_false_rejects": [r["id"] for r in rows if r["expected"] == "answer" and r["best_score"] < settings.min_relevance],
        "gate_false_passes": [r["id"] for r in rows if r["expected"] == "abstain" and r["best_score"] >= settings.min_relevance],
    }
    apos = [r["app_best_score"] for r in rows if r["expected"] == "answer"]
    aneg = [r["app_best_score"] for r in rows if r["expected"] == "abstain"]
    app_gate_res = {
        "auroc": auroc(apos, aneg),
        "answerable_pass_rate": statistics.mean(p >= settings.min_relevance for p in apos) if apos else None,
        "unanswerable_reject_rate": statistics.mean(n < settings.min_relevance for n in aneg) if aneg else None,
        "post_gate_context_recall": statistics.mean(r["app_post_gate_recall"] for r in labelled if r["expected"] == "answer"),
        "answerable_best_score": {"min": min(apos), "median": statistics.median(apos)} if apos else None,
        "unanswerable_best_score": {"max": max(aneg), "median": statistics.median(aneg)} if aneg else None,
        "gate_false_rejects": [r["id"] for r in rows if r["expected"] == "answer" and r["app_best_score"] < settings.min_relevance],
        "gate_false_passes": [r["id"] for r in rows if r["expected"] == "abstain" and r["app_best_score"] >= settings.min_relevance],
    }
    return {"max_words": max_words, "n_chunks": len(chunks), "embed_seconds": round(embed_s, 2),
            "query_seconds_mean": round(query_s, 4), "summary": summary, "by_reasoning": breakdown, "gate": gate,
            "app_gate": app_gate_res,
            "rows": rows}


def write_report(path: Path, res: dict, ks: list[int]):
    k_main = settings.top_k
    L = ["# D3M evaluation — stage 3-4: retrieval and relevance gate\n",
         f"Embedder: `{res['embedder']}`. {res['n_questions']} questions ({res['n_labelled']} with labelled evidence). "
         f"App settings: TOP_K={k_main}, MIN_RELEVANCE={settings.min_relevance}, RELATIVE_CUTOFF={settings.relative_cutoff}. "
         "Relevance = the chunk contains a gold evidence quote. Headline metrics in **bold**.\n"]
    for cfg in res["configs"]:
        s = cfg["summary"]
        L += [f"## Chunk size {cfg['max_words']} words ({cfg['n_chunks']} chunks)\n",
              "| Retriever | " + " | ".join(f"{'**' if k == k_main else ''}recall@{k}{'**' if k == k_main else ''}" for k in ks) +
              f" | hit@1 | full@{k_main} | precision@1 | precision@{k_main} | **MRR** | nDCG@{k_main} | R-prec |",
              "|---|" + "---|" * (len(ks) + 7)]
        for name in RETRIEVERS:
            m = s[name]
            L.append(f"| {LABELS[name]} | " + " | ".join(fmt(m[f'recall@{k}']) for k in ks) +
                     f" | {fmt(m['hit@1'])} | {fmt(m[f'full@{k_main}'])} | {fmt(m['precision@1'])} | {fmt(m[f'precision@{k_main}'])} | "
                     f"{fmt(m['rr'])} | {fmt(m[f'ndcg@{k_main}'])} | {fmt(m['r_precision'])} |")
        L += ["", f"App retrieval by reasoning type (recall@{k_main} / MRR): " +
              ", ".join(f"{k} {v[f'recall@{k_main}']}/{v['MRR']} (n={v['n']})" for k, v in cfg["by_reasoning"].items()), ""]
        ag = cfg["app_gate"]
        L += ["### Relevance gate as deployed (app retrieval, cosine of the fused candidates)\n", "| Metric | Value |", "|---|---|",
              f"| **AUROC** best score, answerable vs unanswerable | **{fmt(ag['auroc'])}** |",
              f"| Answerable pass rate / unanswerable reject rate at MIN_RELEVANCE={settings.min_relevance} | {fmt(ag['answerable_pass_rate'])} / {fmt(ag['unanswerable_reject_rate'])} |",
              f"| **Post-gate context recall** (evidence in the passages the gate keeps) | **{fmt(ag['post_gate_context_recall'])}** |",
              f"| Best score, answerable min / median · unanswerable max / median | {fmt(ag['answerable_best_score']['min'])} / {fmt(ag['answerable_best_score']['median'])} · {fmt(ag['unanswerable_best_score']['max'])} / {fmt(ag['unanswerable_best_score']['median'])} |",
              f"| Gate false rejects (answerable stopped) | {', '.join(ag['gate_false_rejects']) or '–'} |",
              f"| Gate false passes (unanswerable passed; the LLM must abstain) | {', '.join(ag['gate_false_passes']) or '–'} |", ""]
        g = cfg["gate"]
        L += ["### Relevance gate on dense-only ranking (for comparison)\n", "| Metric | Value |", "|---|---|",
              f"| **AUROC** best score, answerable vs unanswerable | **{fmt(g['auroc'])}** |",
              f"| Answerable pass rate at MIN_RELEVANCE={g['min_relevance']} | {fmt(g['answerable_pass_rate'])} |",
              f"| Unanswerable reject rate at MIN_RELEVANCE={g['min_relevance']} | {fmt(g['unanswerable_reject_rate'])} |",
              f"| **Post-gate context recall** (evidence in passages kept for the LLM) | **{fmt(g['post_gate_context_recall'])}** |",
              f"| Best score, answerable: min / median | {fmt(g['answerable_best_score']['min'])} / {fmt(g['answerable_best_score']['median'])} |",
              f"| Best score, unanswerable: max / median | {fmt(g['unanswerable_best_score']['max'])} / {fmt(g['unanswerable_best_score']['median'])} |",
              f"| Suggested threshold (max balanced accuracy {g['suggested_threshold_balanced_accuracy']}) | {fmt(g['suggested_threshold'])} |",
              f"| Gate false rejects (answerable stopped) | {', '.join(g['gate_false_rejects']) or '–'} |",
              f"| Gate false passes (unanswerable passed; the LLM must abstain) | {', '.join(g['gate_false_passes']) or '–'} |", ""]
        misses = [r for r in cfg["rows"] if "app" in r and r["app"][f"recall@{k_main}"] < 1]
        if misses:
            L += [f"### App retrieval misses at k={k_main}\n", f"| ID | reasoning | recall@{k_main} | first relevant rank | top-1 chunk: cosine, dense/sparse rank (section) |", "|---|---|---|---|---|"]
            for r in misses:
                t = r["top_app"][0] if r["top_app"] else {"score": "–", "dense_rank": "–", "sparse_rank": "–", "section": ""}
                L.append(f"| {r['id']} | {r['reasoning']} | {fmt(r['app'][f'recall@{k_main}'])} | {r['app']['first_relevant_rank'] or '–'} | "
                         f"{t['score']}, {t['dense_rank']}/{t['sparse_rank']} `{t['section'][:40]}` |")
            L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(HERE / "dataset.json"))
    ap.add_argument("--chunk-sizes", default=str(settings.chunk_max_words), help="comma-separated CHUNK_MAX_WORDS values")
    ap.add_argument("--ks", default=f"1,3,5,{settings.top_k},10")
    ap.add_argument("--out", default=str(HERE / "reports"))
    a = ap.parse_args()
    ds = load_dataset(a.dataset)
    ks = sorted({int(k) for k in a.ks.split(",")})
    embedder = get_embedder()
    configs = [run_config(ds, int(s), ks, embedder) for s in a.chunk_sizes.split(",")]
    from app.store import vector_store
    vector_store().client.close()  # release the embedded Qdrant cleanly (avoids noise at interpreter shutdown)
    res = {"embedder": embedder.name, "n_questions": len(ds["cases"]),
           "n_labelled": sum(1 for c in ds["cases"] if c["evidence"]), "ks": ks, "configs": configs}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^a-z0-9]+", "-", settings.embed_backend.lower())
    (out / f"retrieval_{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_report(out / f"retrieval_{tag}.md", res, ks)
    k = settings.top_k
    for cfg in configs:
        for name in RETRIEVERS:
            m = cfg["summary"][name]
            print(f"[{cfg['max_words']}w] {name:10s} recall@1={fmt(m['recall@1'])} recall@{k}={fmt(m[f'recall@{k}'])} "
                  f"precision@{k}={fmt(m[f'precision@{k}'])} MRR={fmt(m['rr'])} nDCG@{k}={fmt(m[f'ndcg@{k}'])}")
        g = cfg["app_gate"]
        print(f"[{cfg['max_words']}w] app gate AUROC={fmt(g['auroc'])} pass={fmt(g['answerable_pass_rate'])} "
              f"reject={fmt(g['unanswerable_reject_rate'])} post-gate recall={fmt(g['post_gate_context_recall'])}")
    print(f"-> {out / f'retrieval_{tag}.md'}")


if __name__ == "__main__":
    main()
