# D3M evaluation — stage 3-4: retrieval and relevance gate

Embedder: `sentence-transformers:Qwen/Qwen3-Embedding-0.6B@cpu`. 77 questions (69 with labelled evidence). App settings: TOP_K=6, MIN_RELEVANCE=0.5, RELATIVE_CUTOFF=0.15. Relevance = the chunk contains a gold evidence quote. Headline metrics in **bold**.

## Chunk size 180 words (28 chunks)

| Retriever | recall@1 | recall@3 | recall@5 | **recall@6** | recall@10 | hit@1 | full@6 | precision@1 | precision@6 | **MRR** | nDCG@6 | R-prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **app** (deployed: dense + sparse, RRF, version tie-break) | 0.785 | 0.937 | 0.944 | 0.981 | 0.981 | 0.826 | 0.971 | 0.826 | 0.188 | 0.896 | 0.913 | 0.848 |
| dense only | 0.734 | 0.908 | 0.944 | 0.973 | 0.988 | 0.783 | 0.971 | 0.783 | 0.188 | 0.856 | 0.880 | 0.768 |
| BM25 (in-memory) | 0.667 | 0.836 | 0.908 | 0.930 | 0.952 | 0.681 | 0.913 | 0.696 | 0.176 | 0.798 | 0.814 | 0.703 |
| dense + BM25, RRF k=60 (in-memory) | 0.778 | 0.952 | 0.973 | 0.973 | 0.981 | 0.812 | 0.957 | 0.826 | 0.186 | 0.899 | 0.906 | 0.826 |

App retrieval by reasoning type (recall@6 / MRR): ambiguous 0.75/0.667 (n=2), conditional 1.0/0.944 (n=18), cross_reference 0.833/0.767 (n=5), document_header 1.0/0.9 (n=5), multi_clause 1.0/0.792 (n=4), single_clause 1.0/0.914 (n=35)

### Relevance gate as deployed (app retrieval, cosine of the fused candidates)

| Metric | Value |
|---|---|
| **AUROC** best score, answerable vs unanswerable | **0.795** |
| Answerable pass rate / unanswerable reject rate at MIN_RELEVANCE=0.5 | 0.879 / 0.375 |
| **Post-gate context recall** (evidence in the passages the gate keeps) | **0.836** |
| Best score, answerable min / median · unanswerable max / median | 0.336 / 0.724 · 0.743 / 0.541 |
| Gate false rejects (answerable stopped) | DEF01, DEF05, SC01, SC02, MD01, MD02, MD04, MD05 |
| Gate false passes (unanswerable passed; the LLM must abstain) | NA01, NA03, NA05, NA07, NA08 |

### Relevance gate on dense-only ranking (for comparison)

| Metric | Value |
|---|---|
| **AUROC** best score, answerable vs unanswerable | **0.795** |
| Answerable pass rate at MIN_RELEVANCE=0.5 | 0.879 |
| Unanswerable reject rate at MIN_RELEVANCE=0.5 | 0.375 |
| **Post-gate context recall** (evidence in passages kept for the LLM) | **0.836** |
| Best score, answerable: min / median | 0.336 / 0.724 |
| Best score, unanswerable: max / median | 0.743 / 0.541 |
| Suggested threshold (max balanced accuracy 0.816) | 0.645 |
| Gate false rejects (answerable stopped) | DEF01, DEF05, SC01, SC02, MD01, MD02, MD04, MD05 |
| Gate false passes (unanswerable passed; the LLM must abstain) | NA01, NA03, NA05, NA07, NA08 |

### App retrieval misses at k=6

| ID | reasoning | recall@6 | first relevant rank | top-1 chunk: cosine, dense/sparse rank (section) |
|---|---|---|---|---|
| DL08 | cross_reference | 0.500 | 3 | 0.7211, 1/1 `3. REQUIREMENTS > 3.8. Facilities to be ` |
| PA05 | cross_reference | 0.667 | 1 | 0.711, 1/3 `3. REQUIREMENTS > 3.3. Cancellation of F` |
| AM01 | ambiguous | 0.500 | 3 | 0.396, 2/1 `3. REQUIREMENTS > 3.6. Compensation by F` |

## Chunk size 120 words (39 chunks)

| Retriever | recall@1 | recall@3 | recall@5 | **recall@6** | recall@10 | hit@1 | full@6 | precision@1 | precision@6 | **MRR** | nDCG@6 | R-prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **app** (deployed: dense + sparse, RRF, version tie-break) | 0.693 | 0.915 | 0.959 | 0.981 | 0.981 | 0.710 | 0.971 | 0.739 | 0.188 | 0.843 | 0.868 | 0.717 |
| dense only | 0.686 | 0.908 | 0.959 | 0.973 | 0.988 | 0.725 | 0.971 | 0.725 | 0.186 | 0.827 | 0.856 | 0.720 |
| BM25 (in-memory) | 0.667 | 0.816 | 0.845 | 0.874 | 0.932 | 0.681 | 0.870 | 0.696 | 0.164 | 0.780 | 0.783 | 0.679 |
| dense + BM25, RRF k=60 (in-memory) | 0.708 | 0.886 | 0.973 | 0.973 | 0.988 | 0.739 | 0.957 | 0.754 | 0.186 | 0.846 | 0.865 | 0.734 |

App retrieval by reasoning type (recall@6 / MRR): ambiguous 1.0/0.625 (n=2), conditional 1.0/0.769 (n=18), cross_reference 0.733/0.85 (n=5), document_header 1.0/0.8 (n=5), multi_clause 1.0/0.792 (n=4), single_clause 1.0/0.905 (n=35)

### Relevance gate as deployed (app retrieval, cosine of the fused candidates)

| Metric | Value |
|---|---|
| **AUROC** best score, answerable vs unanswerable | **0.831** |
| Answerable pass rate / unanswerable reject rate at MIN_RELEVANCE=0.5 | 0.894 / 0.375 |
| **Post-gate context recall** (evidence in the passages the gate keeps) | **0.859** |
| Best score, answerable min / median · unanswerable max / median | 0.336 / 0.736 · 0.697 / 0.559 |
| Gate false rejects (answerable stopped) | DEF01, SC01, SC02, MD01, MD02, MD04, MD05 |
| Gate false passes (unanswerable passed; the LLM must abstain) | NA01, NA03, NA05, NA07, NA08 |

### Relevance gate on dense-only ranking (for comparison)

| Metric | Value |
|---|---|
| **AUROC** best score, answerable vs unanswerable | **0.831** |
| Answerable pass rate at MIN_RELEVANCE=0.5 | 0.894 |
| Unanswerable reject rate at MIN_RELEVANCE=0.5 | 0.375 |
| **Post-gate context recall** (evidence in passages kept for the LLM) | **0.866** |
| Best score, answerable: min / median | 0.336 / 0.736 |
| Best score, unanswerable: max / median | 0.697 / 0.559 |
| Suggested threshold (max balanced accuracy 0.841) | 0.698 |
| Gate false rejects (answerable stopped) | DEF01, SC01, SC02, MD01, MD02, MD04, MD05 |
| Gate false passes (unanswerable passed; the LLM must abstain) | NA01, NA03, NA05, NA07, NA08 |

### App retrieval misses at k=6

| ID | reasoning | recall@6 | first relevant rank | top-1 chunk: cosine, dense/sparse rank (section) |
|---|---|---|---|---|
| DL05 | cross_reference | 0.500 | 1 | 0.7158, 3/1 `3. REQUIREMENTS > 3.8. Facilities to be ` |
| DL08 | cross_reference | 0.500 | 4 | 0.7211, 1/1 `3. REQUIREMENTS > 3.8. Facilities to be ` |
| PA05 | cross_reference | 0.667 | 1 | 0.7367, 1/2 `3. REQUIREMENTS > 3.3. Cancellation of F` |

## Chunk size 250 words (23 chunks)

| Retriever | recall@1 | recall@3 | recall@5 | **recall@6** | recall@10 | hit@1 | full@6 | precision@1 | precision@6 | **MRR** | nDCG@6 | R-prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **app** (deployed: dense + sparse, RRF, version tie-break) | 0.742 | 0.959 | 0.988 | 0.988 | 0.988 | 0.768 | 0.986 | 0.783 | 0.181 | 0.877 | 0.898 | 0.773 |
| dense only | 0.698 | 0.937 | 0.973 | 0.973 | 0.988 | 0.739 | 0.971 | 0.739 | 0.179 | 0.849 | 0.876 | 0.737 |
| BM25 (in-memory) | 0.681 | 0.865 | 0.901 | 0.930 | 0.995 | 0.696 | 0.927 | 0.710 | 0.172 | 0.815 | 0.830 | 0.715 |
| dense + BM25, RRF k=60 (in-memory) | 0.742 | 0.981 | 0.988 | 0.988 | 0.988 | 0.768 | 0.986 | 0.783 | 0.184 | 0.879 | 0.903 | 0.773 |

App retrieval by reasoning type (recall@6 / MRR): ambiguous 1.0/0.667 (n=2), conditional 1.0/0.972 (n=18), cross_reference 0.833/0.9 (n=5), document_header 1.0/0.767 (n=5), multi_clause 1.0/0.8 (n=4), single_clause 1.0/0.862 (n=35)

### Relevance gate as deployed (app retrieval, cosine of the fused candidates)

| Metric | Value |
|---|---|
| **AUROC** best score, answerable vs unanswerable | **0.799** |
| Answerable pass rate / unanswerable reject rate at MIN_RELEVANCE=0.5 | 0.909 / 0.375 |
| **Post-gate context recall** (evidence in the passages the gate keeps) | **0.851** |
| Best score, answerable min / median · unanswerable max / median | 0.423 / 0.712 · 0.697 / 0.559 |
| Gate false rejects (answerable stopped) | DEF01, DEF05, DEF07, MD02, MD04, MD05 |
| Gate false passes (unanswerable passed; the LLM must abstain) | NA01, NA03, NA05, NA07, NA08 |

### Relevance gate on dense-only ranking (for comparison)

| Metric | Value |
|---|---|
| **AUROC** best score, answerable vs unanswerable | **0.799** |
| Answerable pass rate at MIN_RELEVANCE=0.5 | 0.909 |
| Unanswerable reject rate at MIN_RELEVANCE=0.5 | 0.375 |
| **Post-gate context recall** (evidence in passages kept for the LLM) | **0.851** |
| Best score, answerable: min / median | 0.423 / 0.712 |
| Best score, unanswerable: max / median | 0.697 / 0.559 |
| Suggested threshold (max balanced accuracy 0.78) | 0.698 |
| Gate false rejects (answerable stopped) | DEF01, DEF05, DEF07, MD02, MD04, MD05 |
| Gate false passes (unanswerable passed; the LLM must abstain) | NA01, NA03, NA05, NA07, NA08 |

### App retrieval misses at k=6

| ID | reasoning | recall@6 | first relevant rank | top-1 chunk: cosine, dense/sparse rank (section) |
|---|---|---|---|---|
| DL08 | cross_reference | 0.500 | 2 | 0.7211, 1/1 `3. REQUIREMENTS > 3.8. Facilities to be ` |
| PA05 | cross_reference | 0.667 | 1 | 0.71, 1/3 `3. REQUIREMENTS > 3.3. Cancellation of F` |

