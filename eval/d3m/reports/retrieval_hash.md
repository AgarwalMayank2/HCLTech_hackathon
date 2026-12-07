# D3M evaluation — stage 3-4: retrieval and relevance gate

Embedder: `hash-bow-1024`. 77 questions (69 with labelled evidence). App settings: TOP_K=6, MIN_RELEVANCE=0.5, RELATIVE_CUTOFF=0.15. Relevance = the chunk contains a gold evidence quote. Headline metrics in **bold**.

## Chunk size 180 words (32 chunks)

| Retriever | recall@1 | recall@3 | recall@5 | **recall@6** | recall@10 | hit@1 | full@6 | precision@1 | precision@6 | **MRR** | nDCG@6 | R-prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense (app) | 0.384 | 0.645 | 0.790 | 0.790 | 0.848 | 0.406 | 0.783 | 0.406 | 0.145 | 0.569 | 0.609 | 0.415 |
| bm25 | 0.638 | 0.807 | 0.879 | 0.894 | 0.930 | 0.652 | 0.884 | 0.667 | 0.167 | 0.770 | 0.774 | 0.661 |
| hybrid_rrf | 0.507 | 0.775 | 0.826 | 0.841 | 0.923 | 0.536 | 0.826 | 0.536 | 0.155 | 0.691 | 0.709 | 0.524 |

Dense retrieval by reasoning type (recall@6 / MRR): ambiguous 0.75/0.6 (n=2), conditional 0.833/0.506 (n=18), cross_reference 0.3/0.35 (n=5), document_header 0.8/0.308 (n=5), multi_clause 0.375/0.354 (n=4), single_clause 0.886/0.693 (n=35)

### Relevance gate (dense scores)

| Metric | Value |
|---|---|
| **AUROC** best score, answerable vs unanswerable | **0.773** |
| Answerable pass rate at MIN_RELEVANCE=0.5 | 0 |
| Unanswerable reject rate at MIN_RELEVANCE=0.5 | 1 |
| **Post-gate context recall** (evidence in passages kept for the LLM) | **0.000** |
| Best score, answerable: min / median | 0.045 / 0.204 |
| Best score, unanswerable: max / median | 0.250 / 0.127 |
| Suggested threshold (max balanced accuracy 0.784) | 0.150 |
| Gate false rejects (answerable stopped) | DEF01, DEF02, DEF03, DEF04, DEF05, DEF06, DEF07, DEF08, DB01, DB02, DB03, DB04, DB05, DB06, CX01, CX02, CX03, CX04, CX05, CX06, CX07, CX08, CX09, DL01, DL02, DL03, DL04, DL05, DL06, DL07, DL08, DG01, DG02, DG03, DG04, GN01, GN02, GN03, GN04, GN05, GN06, GN07, GN08, GN09, GN10, GN11, GN12, GN13, SC01, SC02, SC03, SC04, SC05, MD01, MD02, MD03, MD04, MD05, PA01, PA02, PA03, PA04, PA05, PA06, FP01, FP02 |
| Gate false passes (unanswerable passed; the LLM must abstain) | – |

### Dense misses at k=6

| ID | reasoning | recall@6 | first relevant rank | top-1 chunk (section) |
|---|---|---|---|---|
| DEF02 | single_clause | 0.000 | 8 | 0.1753 `6Th August, 2010 > 3.3. Cancellation of ` |
| DEF05 | single_clause | 0.000 | 13 | 0.0651 `6Th August, 2010` |
| DEF08 | single_clause | 0.000 | – | 0.1992 `6Th August, 2010` |
| DB03 | conditional | 0.000 | 14 | 0.1473 `6Th August, 2010 > 3.2. Denied Boarding` |
| DB06 | multi_clause | 0.000 | 8 | 0.2815 `6Th August, 2010 > 3.2. Denied Boarding` |
| DL01 | cross_reference | 0.500 | 2 | 0.2421 `2. DEFINITIONS > 2.1. Airline  means  an` |
| DL05 | cross_reference | 0.000 | 16 | 0.1887 `3. REQUIREMENTS > 3.1. Information about` |
| DL06 | conditional | 0.000 | 15 | 0.1472 `2. DEFINITIONS > 2.1. Airline  means  an` |
| DL08 | cross_reference | 0.000 | 9 | 0.1847 `2. DEFINITIONS > 2.1. Airline  means  an` |
| GN07 | multi_clause | 0.000 | 11 | 0.2043 `6Th August, 2010 > 3.10. General` |
| MD02 | document_header | 0.000 | 8 | 0.0454 `6Th August, 2010 > 3.3. Cancellation of ` |
| PA03 | conditional | 0.000 | 18 | 0.0941 `2. DEFINITIONS > 2.1. Airline  means  an` |
| PA04 | single_clause | 0.000 | 10 | 0.1543 `6Th August, 2010` |
| PA05 | cross_reference | 0.000 | 13 | 0.1518 `2. DEFINITIONS > 2.1. Airline  means  an` |
| PA06 | multi_clause | 0.500 | 5 | 0.1821 `1. INTRODUCTION > 1.2. The Government ac` |
| AM01 | ambiguous | 0.500 | 5 | 0.148 `6Th August, 2010 > 3.6. Compensation by ` |

## Chunk size 120 words (42 chunks)

| Retriever | recall@1 | recall@3 | recall@5 | **recall@6** | recall@10 | hit@1 | full@6 | precision@1 | precision@6 | **MRR** | nDCG@6 | R-prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense (app) | 0.384 | 0.623 | 0.758 | 0.809 | 0.838 | 0.406 | 0.812 | 0.406 | 0.150 | 0.565 | 0.604 | 0.396 |
| bm25 | 0.587 | 0.773 | 0.845 | 0.860 | 0.925 | 0.609 | 0.870 | 0.623 | 0.164 | 0.742 | 0.739 | 0.611 |
| hybrid_rrf | 0.464 | 0.754 | 0.824 | 0.853 | 0.918 | 0.493 | 0.855 | 0.493 | 0.159 | 0.659 | 0.684 | 0.470 |

Dense retrieval by reasoning type (recall@6 / MRR): ambiguous 0.75/0.6 (n=2), conditional 0.861/0.503 (n=18), cross_reference 0.367/0.471 (n=5), document_header 0.8/0.302 (n=5), multi_clause 0.5/0.392 (n=4), single_clause 0.886/0.666 (n=35)

### Relevance gate (dense scores)

| Metric | Value |
|---|---|
| **AUROC** best score, answerable vs unanswerable | **0.742** |
| Answerable pass rate at MIN_RELEVANCE=0.5 | 0 |
| Unanswerable reject rate at MIN_RELEVANCE=0.5 | 1 |
| **Post-gate context recall** (evidence in passages kept for the LLM) | **0.000** |
| Best score, answerable: min / median | 0.053 / 0.208 |
| Best score, unanswerable: max / median | 0.335 / 0.135 |
| Suggested threshold (max balanced accuracy 0.739) | 0.163 |
| Gate false rejects (answerable stopped) | DEF01, DEF02, DEF03, DEF04, DEF05, DEF06, DEF07, DEF08, DB01, DB02, DB03, DB04, DB05, DB06, CX01, CX02, CX03, CX04, CX05, CX06, CX07, CX08, CX09, DL01, DL02, DL03, DL04, DL05, DL06, DL07, DL08, DG01, DG02, DG03, DG04, GN01, GN02, GN03, GN04, GN05, GN06, GN07, GN08, GN09, GN10, GN11, GN12, GN13, SC01, SC02, SC03, SC04, SC05, MD01, MD02, MD03, MD04, MD05, PA01, PA02, PA03, PA04, PA05, PA06, FP01, FP02 |
| Gate false passes (unanswerable passed; the LLM must abstain) | – |

### Dense misses at k=6

| ID | reasoning | recall@6 | first relevant rank | top-1 chunk (section) |
|---|---|---|---|---|
| DEF02 | single_clause | 0.000 | 9 | 0.194 `6Th August, 2010 > 3.3. Cancellation of ` |
| DEF05 | single_clause | 0.000 | 17 | 0.0651 `6Th August, 2010` |
| DEF08 | single_clause | 0.000 | – | 0.1698 `6Th August, 2010` |
| DB03 | conditional | 0.000 | 16 | 0.1423 `6Th August, 2010 > 3.2. Denied Boarding` |
| DB06 | multi_clause | 0.500 | 1 | 0.2507 `6Th August, 2010 > 3.2. Denied Boarding` |
| DL01 | cross_reference | 0.500 | 1 | 0.2521 `6Th August, 2010 > 3.4. Delays in Flight` |
| DL05 | cross_reference | 0.000 | 20 | 0.1887 `3. REQUIREMENTS > 3.1. Information about` |
| DL06 | conditional | 0.500 | 2 | 0.1405 `2. DEFINITIONS > 2.1. Airline  means  an` |
| DL08 | cross_reference | 0.000 | 18 | 0.1853 `2. DEFINITIONS > 2.1. Airline  means  an` |
| GN07 | multi_clause | 0.000 | 15 | 0.2043 `6Th August, 2010 > 3.10. General` |
| MD02 | document_header | 0.000 | 9 | 0.0726 `6Th August, 2010` |
| PA03 | conditional | 0.000 | 25 | 0.0972 `2. DEFINITIONS > 2.1. Airline  means  an` |
| PA04 | single_clause | 0.000 | 13 | 0.1338 `6Th August, 2010` |
| PA05 | cross_reference | 0.333 | 4 | 0.1367 `3. REQUIREMENTS > 3.1. Information about` |
| PA06 | multi_clause | 0.500 | 6 | 0.1815 `3. REQUIREMENTS > 3.1. Information about` |
| AM01 | ambiguous | 0.500 | 5 | 0.148 `6Th August, 2010 > 3.6. Compensation by ` |

## Chunk size 250 words (30 chunks)

| Retriever | recall@1 | recall@3 | recall@5 | **recall@6** | recall@10 | hit@1 | full@6 | precision@1 | precision@6 | **MRR** | nDCG@6 | R-prec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense (app) | 0.384 | 0.674 | 0.802 | 0.824 | 0.872 | 0.391 | 0.812 | 0.391 | 0.152 | 0.565 | 0.617 | 0.405 |
| bm25 | 0.645 | 0.838 | 0.882 | 0.896 | 0.952 | 0.667 | 0.899 | 0.681 | 0.174 | 0.790 | 0.795 | 0.658 |
| hybrid_rrf | 0.543 | 0.790 | 0.853 | 0.860 | 0.959 | 0.565 | 0.855 | 0.565 | 0.159 | 0.709 | 0.727 | 0.567 |

Dense retrieval by reasoning type (recall@6 / MRR): ambiguous 0.75/0.6 (n=2), conditional 0.833/0.48 (n=18), cross_reference 0.467/0.431 (n=5), document_header 0.8/0.345 (n=5), multi_clause 0.75/0.258 (n=4), single_clause 0.886/0.692 (n=35)

### Relevance gate (dense scores)

| Metric | Value |
|---|---|
| **AUROC** best score, answerable vs unanswerable | **0.784** |
| Answerable pass rate at MIN_RELEVANCE=0.5 | 0 |
| Unanswerable reject rate at MIN_RELEVANCE=0.5 | 1 |
| **Post-gate context recall** (evidence in passages kept for the LLM) | **0.000** |
| Best score, answerable: min / median | 0.045 / 0.213 |
| Best score, unanswerable: max / median | 0.272 / 0.127 |
| Suggested threshold (max balanced accuracy 0.807) | 0.138 |
| Gate false rejects (answerable stopped) | DEF01, DEF02, DEF03, DEF04, DEF05, DEF06, DEF07, DEF08, DB01, DB02, DB03, DB04, DB05, DB06, CX01, CX02, CX03, CX04, CX05, CX06, CX07, CX08, CX09, DL01, DL02, DL03, DL04, DL05, DL06, DL07, DL08, DG01, DG02, DG03, DG04, GN01, GN02, GN03, GN04, GN05, GN06, GN07, GN08, GN09, GN10, GN11, GN12, GN13, SC01, SC02, SC03, SC04, SC05, MD01, MD02, MD03, MD04, MD05, PA01, PA02, PA03, PA04, PA05, PA06, FP01, FP02 |
| Gate false passes (unanswerable passed; the LLM must abstain) | – |

### Dense misses at k=6

| ID | reasoning | recall@6 | first relevant rank | top-1 chunk (section) |
|---|---|---|---|---|
| DEF02 | single_clause | 0.000 | 9 | 0.1957 `6Th August, 2010 > 3.3. Cancellation of ` |
| DEF05 | single_clause | 0.000 | 12 | 0.1276 `6Th August, 2010` |
| DEF08 | single_clause | 0.000 | – | 0.1698 `6Th August, 2010` |
| DB03 | conditional | 0.000 | 13 | 0.1376 `6Th August, 2010 > 3.2. Denied Boarding` |
| DB06 | multi_clause | 0.500 | 3 | 0.2886 `6Th August, 2010` |
| DL01 | cross_reference | 0.500 | 2 | 0.2421 `2. DEFINITIONS > 2.1. Airline  means  an` |
| DL05 | cross_reference | 0.000 | 14 | 0.1887 `3. REQUIREMENTS > 3.1. Information about` |
| DL06 | conditional | 0.500 | 5 | 0.1472 `2. DEFINITIONS > 2.1. Airline  means  an` |
| DL08 | cross_reference | 0.500 | 3 | 0.1847 `2. DEFINITIONS > 2.1. Airline  means  an` |
| MD02 | document_header | 0.000 | 7 | 0.0454 `6Th August, 2010 > 3.3. Cancellation of ` |
| PA03 | conditional | 0.000 | 20 | 0.0941 `2. DEFINITIONS > 2.1. Airline  means  an` |
| PA04 | single_clause | 0.000 | 10 | 0.1291 `6Th August, 2010` |
| PA05 | cross_reference | 0.333 | 4 | 0.1518 `2. DEFINITIONS > 2.1. Airline  means  an` |
| PA06 | multi_clause | 0.500 | 6 | 0.1821 `1. INTRODUCTION > 1.2. The Government ac` |
| FP01 | conditional | 0.500 | 4 | 0.1476 `6Th August, 2010` |
| AM01 | ambiguous | 0.500 | 5 | 0.148 `6Th August, 2010 > 3.6. Compensation by ` |

