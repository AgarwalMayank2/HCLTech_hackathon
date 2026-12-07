# D3M evaluation — stage 1-2: parsing, metadata, chunking

Document: `corpus/D3M-M4(R4_Jan2023).pdf`. Parser and chunker: the app's own (`app/ingestion.py`, `app/chunking.py`). Headline metrics are in **bold**.

## Parsing and metadata

| Metric | Value |
|---|---|
| Pages parsed / expected | 8 / 8 |
| **Evidence text coverage** (gold quotes + clause anchors found in extracted text) | **1.000** |
| Page attribution (gold quotes found on their labelled page) | 1.000 |
| Title extracted correctly | yes (got `Facilities to be provided to passengers by airlines due to denied boarding, cancellation of flights and delays in flights.`, source: header) |
| Version extracted correctly | yes (got `4`) |
| Effective date extracted correctly | yes (got `2023-02-15`) |

## Chunking

| max words / overlap | chunks | words min/med/max | **evidence integrity** | clause text preserved | single-chunk answerable | clause attr. | section attr. | page attr. | no section id | boilerplate rate | spurious clause ids |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 180 / 30 | 28 | 6/112.0/180 | **1.000** | 1 | 0.971 | 1 | 1 | 1 | 0.071 | 0.071 | – |
| 120 / 30 | 39 | 6/77/119 | **1.000** | 1 | 0.957 | 1 | 1 | 1 | 0.051 | 0.051 | – |
| 250 / 30 | 23 | 6/95/250 | **1.000** | 1 | 0.971 | 1 | 1 | 1 | 0.087 | 0.087 | – |

### Details for 180 / 30

