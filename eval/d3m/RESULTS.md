# D3M evaluation results: DGCA CAR Section 3, Series M, Part IV

Pipeline: hybrid ingestion and retrieval. Hardware: RTX 2050, with Qwen3-Embedding-0.6B on the CPU and Qwen3-4B-AWQ on vLLM.
Dataset: `eval/d3m/dataset.json` (77 questions, gold evidence quotes). Full reports: `reports/ingestion.md`,
`reports/retrieval_st.md`, `reports/e2e.md`.

## Ingestion: parsing and chunking (180-word chunks)

| Metric | Value |
|---|---|
| Title / version / effective date read correctly | ✓ / ✓ / ✓ |
| Clause text preserved | 1.000 |
| Section attribution | 1.000 |
| Passages containing page headers/footers | 0.071 |
| Quote kept whole in one passage | 1.000 |

## Retrieval (69 questions with labelled evidence, k = 6)

| Metric | Value |
|---|---|
| Right passage ranked 1st | 0.785 |
| Found in top 6 | 0.981 |
| MRR | 0.896 |

## End to end (77 questions)

| Metric | Value |
|---|---|
| Overall accuracy | **0.727** (56 / 77) |
| Evidence actually sent to the model | 0.951 |
| Answer accuracy on answerable questions | 0.758 |
| Invented numbers | 0.000 |
| Citation precision / recall | 0.779 / 0.949 |
| Abstention F1 | 0.364 |
| Latency p50 / p95 | 3.9 s / 18.3 s |

By category: factual, numeric, list, procedural and false-premise questions 100%. Definitions 5/8. Metadata 0/5.

## Where the 21 failures come from

| Cause | Count |
|---|---|
| Relevance cut-off (0.50) too strict: blocks metadata and definition questions | 9 |
| Model answered an unanswerable question | 4 |
| Wrong row of a compensation table / required fact missing | 4 |
| Evidence retrieved but not sent to the model | 3 |
| Checker removed a correct claim | 1 |
