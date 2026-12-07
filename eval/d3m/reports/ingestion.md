# D3M evaluation — stage 1-2: parsing, metadata, chunking

Document: `corpus/D3M-M4(R4_Jan2023).pdf`. Parser and chunker: the app's own (`app/ingestion.py`, `app/chunking.py`). Headline metrics are in **bold**.

## Parsing and metadata

| Metric | Value |
|---|---|
| Pages parsed / expected | 8 / 8 |
| **Evidence text coverage** (gold quotes + clause anchors found in extracted text) | **1.000** |
| Page attribution (gold quotes found on their labelled page) | 1.000 |
| Title extracted correctly | no (got `1`, source: first_line) |
| Version extracted correctly | no (got `None`) |
| Effective date extracted correctly | no (got `None`) |

## Chunking

| max words / overlap | chunks | words min/med/max | **evidence integrity** | clause text preserved | single-chunk answerable | clause attr. | section attr. | page attr. | no section id | boilerplate rate | spurious clause ids |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 180 / 30 | 32 | 6/76.0/171 | **0.986** | 0.872 | 0.942 | 0.872 | 0.447 | 0.872 | 0.375 | 0.281 | 0300, 1937, 3500 |
| 120 / 30 | 42 | 6/68.5/119 | **0.986** | 0.872 | 0.928 | 0.872 | 0.447 | 0.872 | 0.333 | 0.214 | 0300, 1937, 3500 |
| 250 / 30 | 30 | 6/71.5/248 | **0.986** | 0.872 | 0.928 | 0.872 | 0.447 | 0.872 | 0.333 | 0.300 | 0300, 1937, 3500 |

### Details for 180 / 30

Gold quotes not contained in any single chunk:

- `Airline means an air transport undertaking with a valid Operating Permit`

Clauses whose first line was taken as a section heading, so their opening words are missing from the chunk text the LLM reads: 1.2, 2.1, 2.7, 3.1.2, 3.3.3, 3.10.3

Clauses with wrong clause or section attribution:

| Clause | Chunk | clause id ok | section id ok | got section |
|---|---|---|---|---|
| 1.2 | None | ❌ | ❌ | – `` |
| 1.3 | 3 | ✅ | ❌ | 1.2 `The Government accordingly considers it necessary ` |
| 1.4 | 3 | ✅ | ❌ | 1.2 `The Government accordingly considers it necessary ` |
| 1.5 | 5 | ✅ | ❌ | – `6Th August, 2010` |
| 1.6 | 5 | ✅ | ❌ | – `6Th August, 2010` |
| 1.7 | 6 | ✅ | ❌ | – `6Th August, 2010` |
| 2.1 | None | ❌ | ❌ | – `` |
| 2.2 | 7 | ✅ | ❌ | 2.1 `Airline  means  an  air  transport  undertaking  w` |
| 2.3 | 7 | ✅ | ❌ | 2.1 `Airline  means  an  air  transport  undertaking  w` |
| 2.4 | 7 | ✅ | ❌ | 2.1 `Airline  means  an  air  transport  undertaking  w` |
| 2.5 | 8 | ✅ | ❌ | – `6Th August, 2010` |
| 2.6 | 8 | ✅ | ❌ | – `6Th August, 2010` |
| 2.7 | None | ❌ | ❌ | – `` |
| 2.8 | 9 | ✅ | ❌ | 2.7 `Volunteer  means  a  person  who  has  presented  ` |
| 2.9 | 9 | ✅ | ❌ | 2.7 `Volunteer  means  a  person  who  has  presented  ` |
| 2.10 | 9 | ✅ | ❌ | 2.7 `Volunteer  means  a  person  who  has  presented  ` |
| 3.1.2 | None | ❌ | ❌ | – `` |
| 3.1.3 | 12 | ✅ | ❌ | – `6Th August, 2010` |
| 3.3.3 | None | ❌ | ❌ | – `` |
| 3.3.4 | 18 | ✅ | ❌ | 3.3.3 `No financial compensation shall be payable to pass` |
| 3.3.5 | 19 | ✅ | ❌ | – `6Th August, 2010` |
| 3.10.2 | 30 | ✅ | ❌ | – `6Th August, 2010` |
| 3.10.3 | None | ❌ | ❌ | – `` |
| 3.10.4 | 31 | ✅ | ❌ | 3.10.3 `Airline shall display policy on their respective w` |
| 3.10.5 | 31 | ✅ | ❌ | 3.10.3 `Airline shall display policy on their respective w` |
| 3.10.6 | 31 | ✅ | ❌ | 3.10.3 `Airline shall display policy on their respective w` |
