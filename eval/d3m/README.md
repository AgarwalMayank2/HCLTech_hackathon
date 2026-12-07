# D3M evaluation: DGCA CAR Section 3, Series M, Part IV

A stage-by-stage evaluation of the RAG pipeline on a real regulation:
`corpus/D3M-M4(R4_Jan2023).pdf`. It is the DGCA Civil Aviation Requirement on facilities and compensation for
passengers affected by denied boarding, flight cancellations and delays (Rev. 4, effective 15 Feb 2023, 8 pages).

The existing `eval/` harness tests version handling on a synthetic corpus. This one tests a single dense legal
document, with numeric slabs, conditions, cross-references ("as per Para 3.8.1 (a)") and exceptions.

## Files

| File | What it is |
|---|---|
| `dataset.json` | 77 gold questions + document-level gold (metadata, sections, clause anchors, boilerplate patterns) |
| `metrics.py` | Metric functions (retrieval@k, precision@k, MRR, nDCG, fact recall, token F1, AUROC, P/R/F1) |
| `eval_ingestion.py` | Stages 1–2: parsing, metadata, chunking (offline, pypdf only) |
| `eval_retrieval.py` | Stages 3–4: retrieval and relevance gate, in-process (dense vs BM25 vs hybrid; chunk-size sweep) |
| `eval_e2e.py` | Stages 5–8: context, generation, citations, abstention, latency, through `POST /query` |
| `reports/` | Generated reports (`*.md`) and raw results (`*.json`) |
| `../../tests/test_d3m_eval.py` | Checks that every gold quote is on its labelled page; tests the metric functions |

## Dataset

Each case looks like this:

```json
{"id": "DB01", "category": "factual_numeric", "reasoning": "conditional", "difficulty": "medium",
 "expected": "answer",
 "question": "What compensation must an airline pay a passenger denied boarding if the alternate flight departs within 24 hours ...?",
 "reference_answer": "200% of the booked one-way basic fare plus airline fuel charge, subject to a maximum of INR 10,000 ...",
 "evidence": [{"clause": "3.2.2(a)", "page": 4, "grade": 2, "quote": "An amount equal to 200% of booked one-way basic fare plus airline fuel"},
              {"clause": "3.2.2",    "page": 4, "grade": 1, "quote": "alternate flight is arranged that is scheduled to depart within one hour"}],
 "must_include": [["200%", "200 %", "200 percent"], ["10,000", "10000"]]}
```

* **`evidence[].quote`** is the relevance label. A chunk is relevant when its normalised text contains the quote
  (normalisation: lower-case, every non-alphanumeric character treated as a space). Labels are not tied to section
  ids or chunk ids, so they stay valid when the chunker changes, and chunking settings can be compared fairly. This
  matters for this PDF: the app's chunker assigns wrong section ids to many chunks (see the ingestion report).
* **`grade`**: 2 = the clause that answers the question; 1 = a supporting clause (a definition or a
  cross-referenced paragraph). Used by nDCG and by `full@k`, which requires every grade-2 item.
* **`must_include`**: required facts. Each inner list holds alternative spellings; at least one must appear.
* **`expected`**: `answer` | `abstain` | `answer_or_clarify` | `abstain_or_answer`.

| Category | n | Tests |
|---|---|---|
| definition | 8 | Definitions in §2 |
| factual / factual_numeric | 14 | One clause, often one amount |
| conditional | 11 | Picking the right slab: block-time, distance, notice period, time of day |
| multi_hop / cross_reference | 6 | Clause + the paragraph it points to (3.4.1 → 3.8.1(a), 3.3.4 → 1.4) |
| exception | 5 | When no compensation is due (force majeure, ATC, missing contact details) |
| list / procedural / scope | 11 | Enumerations, grievance process, applicability |
| metadata | 5 | Header and footer facts: effective date, revision, signatory, file number |
| paraphrase | 4 | Passenger-style wording ("bumped", "put in economy") |
| false_premise | 3 | Wrong cap, wrong notice period, cash for delays |
| unanswerable | 8 | On-topic but absent (baggage, pets, penalties, refund deadline in Part II) |
| ambiguous | 2 | "What is the compensation amount?" |

## Metrics per stage

The **bold** metric is the one to track for each stage. The others explain why it moved.

| Stage | Metrics | Why |
|---|---|---|
| 1 Parsing | **evidence text coverage**, page attribution, metadata (title / version / effective date) correct | Text the parser misses can't be retrieved. Wrong metadata shows up in every citation and version tag |
| 2 Chunking | **evidence integrity** (each gold quote whole in one chunk), clause text preserved, single-chunk answerable, clause/section/page attribution, boilerplate rate, spurious clause ids, size stats | A fact split across chunks or dropped into a heading is half-retrieved at best. Attribution drives the citations users see |
| 3 Retrieval | **recall@k** at k = TOP_K (6), **MRR**; hit@k, full@k, precision@k, nDCG@k, R-precision, for k ∈ {1,3,5,6,10} | The LLM only sees the top-k, so recall@TOP_K bounds answer quality. MRR/nDCG show whether the right clause sits at the top. Precision@k is capped at about 1/k to 2/k because most questions have 1–2 relevant chunks; use it to compare runs, not as an absolute score |
| 4 Relevance gate | **AUROC** of the best score (answerable vs unanswerable), **post-gate context recall**, pass/reject rate at MIN_RELEVANCE, suggested threshold | Shows whether a score threshold can separate the two groups, and what the gate costs in recall |
| 5 Context | **context recall**, context precision | Evidence in the passages actually sent to the LLM, after version/cross-reference expansion and the MAX_SOURCES cap |
| 6 Generation | **answer accuracy** (expected behaviour + all required facts), fact recall, numeric hallucination rate, token F1, optional LLM-judge correctness & faithfulness | In this domain the wrong number is the costly error, so a number that is in neither the document nor the question counts as a failure |
| 7 Citations | **citation precision**, citation recall, claim groundedness (verifier pass rate) | Whether each cited passage supports the claim |
| 8 Abstention | **F1** on unanswerable questions, false-abstention rate, split gate vs LLM | Unanswerable questions should be declined; answerable ones should not be |
| End to end | **overall accuracy**, accuracy by category, latency p50/p95, **first failing stage** per error | Shows where to fix: retrieval → gate → context → generation → verifier |

## Running

Python environment: the app's `.venv` (`make setup`).

```bash
make test                 # includes tests/test_d3m_eval.py (gold quotes still match the PDF)
make eval-d3m-offline     # stages 1-4 with Qwen3-Embedding on CPU; no vLLM. Sweeps chunk size 180/120/250
make eval-d3m             # stages 5-8: temporary isolated API on :8100 with only this PDF + the vLLM server

# individually
.venv/bin/python eval/d3m/eval_ingestion.py --sweep 120,180,250,400
.venv/bin/python eval/d3m/eval_retrieval.py --chunk-sizes 180 --ks 1,3,5,6,10
EMBED_BACKEND=hash .venv/bin/python eval/d3m/eval_retrieval.py      # offline lexical-hash baseline
.venv/bin/python eval/d3m/eval_e2e.py --api http://127.0.0.1:8000     # instance holding ONLY this PDF
.venv/bin/python eval/d3m/eval_e2e.py --ids DB01,DL06,NA07            # a subset
.venv/bin/python eval/d3m/eval_e2e.py --judge-url http://127.0.0.1:8001 --judge-model qwen3-4b
EMBED_BACKEND=hash LLM_BACKEND=extractive MIN_RELEVANCE=0.2 \
  .venv/bin/python eval/d3m/eval_e2e.py --inprocess                    # smoke test, no models or servers
```

Notes:

* `eval_retrieval.py` reproduces the app's retrieval in-process: same parser, chunker, embedding text
  (`"{title} ({version}) - {section_path}\n{text}"`) and exact cosine ranking. It also ranks with BM25 and with a
  BM25+dense hybrid (reciprocal rank fusion), so you can see whether hybrid search would help before building it.
* The gate threshold (`MIN_RELEVANCE=0.50`) is calibrated for Qwen3-Embedding. With `EMBED_BACKEND=hash` the scores
  are on another scale, so the gate rows of `retrieval_hash.md` mean nothing. Use that report only as a lexical
  baseline for the ranking metrics.
* The LLM judge is optional, and any OpenAI-compatible server works (`JUDGE_API_KEY` for hosted ones). When
  Qwen3-4B judges its own answers it is lenient, so use a stronger model if you have one. The default metrics
  are deterministic.
* `must_include` checks are lexical. A correct answer in unusual wording ("twice the fare" for "200%") is counted
  as missing a fact; the per-question table shows the answer so you can review it.

## Findings so far (offline stages, app defaults)

From `reports/ingestion.md`. These come from the app's parser and chunker as they are now:

* **Metadata extraction fails on this PDF.** The title comes out as `"1"` (the page number is the first extracted
  line). Version and effective date are not found (`Rev. 4` sits in the footer; `EFFECTIVE: 15th February 2023`
  shares a line with the issue date, and `15th` does not parse). Every answer is therefore tagged
  "unknown version status".
* **Section attribution is 0.45.** The running page header `6TH AUGUST, 2010` is detected as an ALL-CAPS
  heading, so most chunks after page 1 get section `"6Th August, 2010"` with no section id. Wrapped first lines of
  clauses (1.2, 2.1, 2.7, 3.1.2, 3.3.3, 3.10.3) become fake headings, and their opening words are missing from the
  chunk text the LLM reads.
* About 28% of chunks contain page footers/headers. Line-initial numbers such as `1937`, `0300` and `3500` become
  clause ids.

The embedding and end-to-end numbers (`reports/retrieval_st.md`, `reports/e2e.md`) are produced by
`make eval-d3m-offline` / `make eval-d3m` on the Linux/GPU deployment.
