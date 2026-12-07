# Policy Document Q&A and Compliance Evidence Assistant — Implemented Pipeline

A document-grounded assistant for the policy documents **you upload**. It answers questions with exact source
references. When different versions of a policy, or different policies, give different answers, it shows **what
each one says** side by side in the answer. It abstains when the documents do not support an answer
(Use Case 2, HCLTech hackathon). Everything runs locally on one laptop: no cloud services, no Docker, no sign-in.

> Document-grounded information only — not legal or compliance approval.

---

## 1. Architecture

One Qdrant point represents one passage. Both search methods return the same point ID, so the app can combine their results and show one citation.

```mermaid
flowchart TD
    A["Upload PDF, DOCX, TXT or MD"] --> B{"Same file hash?"}
    B -->|Yes| C["Return existing document"]
    B -->|No| D["Parse text and metadata"]
    D --> E["Group clauses and retain source pages"]
    E --> F["Qwen dense embedding"]
    E --> G["BM25 sparse weights"]
    F --> H["Write both vectors and the citation to Qdrant"]
    G --> H
    H --> I["Register document in SQLite"]
    I --> J["Update current and historical version labels"]
```

```mermaid
flowchart TD
    A["Question"] --> B["Semantic search"]
    A --> C["Keyword and clause search"]
    B --> D["Fuse ranks and resolve close version matches"]
    C --> D
    D --> E{"Enough semantic evidence?"}
    E -->|No| F["Abstain or ask for clarification"]
    E -->|Yes| G["Add clause continuations, versions and references"]
    G --> H["Generate claims with Qwen3-4B"]
    H --> I{"Citations support claims?"}
    I -->|Yes| J["Show supported claims with citations"]
    I -->|No| F
    J --> K["Record query and feedback in SQLite"]
    F --> K
```

| Diagram box | Implementation |
|---|---|
| FastAPI | `app/main.py`: REST API and the single-page web UI (`app/static/index.html`) |
| Chunking and indexing (with document versioning at ingestion time), Qwen-0.6B | `ingestion.py` (PDF/DOCX/TXT parsing, metadata), `chunking.py` (section/clause-aware chunks), `indexing.py` (embedding with **Qwen3-Embedding-0.6B**, upsert, metadata edits), `versioning.recompute_family` (which version is current) |
| Qdrant | `store.py`: Qdrant via `qdrant-client` in **embedded on-disk mode** (`storage/qdrant`). Set `QDRANT_URL` to use a Qdrant server instead, with no code change |
| Query embeddings | `embeddings.py`: same model, with the Qwen3 query instruction prefix |
| Relevant chunks → LLM | `store.VectorStore.search` combines dense and sparse ranks. `pipeline.ask` checks relevance and gathers evidence. |
| Version comparisons ("if change in versions") | `versioning.compare_versions`: for each retrieved document that has other versions, fetch **the same clause from every version**, diff it, and give the differing clauses to the LLM so it can show what each version says |
| LLM (Qwen3-4B) | `llm.py`: **Qwen3-4B (AWQ 4-bit)** served by **vLLM** (OpenAI-compatible API), JSON-schema guided decoding, thinking disabled, temperature 0, fixed seed |
| If enough relevance → answer (with citations) | `pipeline.verify_claims` / `verify_comparisons`: every statement, and every "what this version says" position, must be supported by its own cited source |
| If not → abstain or ask for clarification | Relevance gate, the model's `insufficient_evidence` / `needs_clarification` statuses, and the verifier rejecting all claims |
| Feedback (→ LLM) | `POST /feedback`: rating and comment are stored. An optional *clarification* re-runs the question through the pipeline as a linked follow-up |
| User interface | Local web UI served by FastAPI. The diagram placed it on AWS; for now it is deployed on this PC |

---

## 2. Local deployment on this PC

For the Windows CPU ingestion demo, see [README.md](README.md#test-ingestion-on-windows-with-command-prompt). The full Linux configuration below comes from the original deployment.

| Resource | Value | Consequence |
|---|---|---|
| GPU | NVIDIA RTX 2050, **4 GB** VRAM (Ampere, CUDA 13.2 driver) | Qwen3-4B in fp16 needs ~8 GB, so **vLLM 0.34.0** serves the official **`Qwen/Qwen3-4B-AWQ`** 4-bit checkpoint (2.5 GiB loaded) with a 4k context, eager mode and at most 2 concurrent sequences. The KV cache is sized explicitly (`--kv-cache-memory 640000000` ≈ 4,288 tokens): the default utilisation-based budget left 0 bytes after the weights. VRAM in use: ~3.6 of 4 GB |
| RAM | 15 GB | Qwen3-Embedding-0.6B runs **on the CPU** in the API process (sentence-transformers). The GPU is fully used by vLLM, and a 0.6B encoder on CPU takes milliseconds per query |
| Docker | not used (it needs root here, and the brief says no containers for now) | Qdrant runs embedded in-process; vLLM runs from its own virtualenv |

```
vLLM  (.venv-vllm)  127.0.0.1:8001   Qwen/Qwen3-4B-AWQ, served as "qwen3-4b"   GPU
API   (.venv)       127.0.0.1:8000   FastAPI + UI + embedded Qdrant + SQLite + Qwen3-Embedding-0.6B (CPU)
```

### Deploy: one command

```bash
cd HCLTech_hackathon
make deploy
```

Then open http://127.0.0.1:8000 and upload your documents. **No documents are preloaded**: the index starts
empty, and only what you upload is ingested.

`make deploy` runs these steps in order. It is idempotent: each step is skipped when it's already done, so
re-running it on a live system takes under a second.

0. `preflight`: checks for Linux, Python 3.10–3.13 with `venv`, `curl`/`setsid`/`nohup`, a working NVIDIA GPU
   (unless a remote LLM is used) and free disk space, and stops with a clear message before installing anything.
1. `setup`: creates `.venv` (CPU torch + `requirements.txt`) and `.venv-vllm` (`requirements-vllm.txt`).
   They are separate because vLLM pins its own CUDA torch. A venv is rebuilt only when its requirements file changes.
2. `models`: makes sure `Qwen/Qwen3-4B-AWQ` and `Qwen/Qwen3-Embedding-0.6B` are in the Hugging Face cache. There is
   no network call if they are already cached.
3. `up-vllm`: starts `scripts/run_vllm.sh` in the background (pid in `storage/run/`, log in `storage/logs/`) and
   waits for it. If it dies during startup, it prints the last log lines and fails.
4. `warmup`: sends one tiny generation straight to vLLM, so the first real question doesn't pay for GPU kernel
   loading. It is not written to the audit log.
5. `up-api`: starts the API and waits for `/health`. The API loads the embedding model before it reports healthy.

Measured on this PC: ~1 minute when the venvs and models are already present (vLLM ready in ~45 s, API ~12 s);
~0.4 s when everything is already running.

| Command | What it does |
|---|---|
| `make deploy` | Everything above. The UI and API are then at http://127.0.0.1:8000 |
| `make ingest DIR=/path/to/policies` | Uploads every PDF/DOCX/TXT/MD in a folder of **your** documents (an alternative to drag-and-drop) |
| `make status` / `make logs` | Running services + `/health` / last lines of both logs |
| `make down` | Stops the API and vLLM (the whole process group, so vLLM's engine process exits too) |
| `make test` | Offline tests (no GPU or models needed) |
| `make eval` / `make calibrate` | Evaluation / relevance-threshold calibration on the synthetic eval corpus, in a **separate temporary instance**: your index is never touched |
| `make reset` | `down` + delete the index, registry, audit log and uploaded files |
| `make distclean` | `reset` + remove both venvs (model weights stay in the HF cache) |

Ports and models can be overridden, e.g. `make deploy API_PORT=9000 VLLM_PORT=9001`.

**Other machines.** The repo is portable to any Linux machine with an NVIDIA GPU:
* `scripts/run_vllm.sh` picks a **GPU profile from the free VRAM**: *small* (3.3–10 GB free: 4k context, eager mode,
  0.6 GiB KV cache; this is the tested RTX 2050 setup) or *large* (≥ 10 GB: 8k context, CUDA graphs, 85% of memory).
  It stops with a clear message below 3.3 GB. Override with `VLLM_PROFILE=small|large`.
* **No GPU on this machine:** `make deploy LLM_URL=http://<gpu-host>:8001` runs only the API, UI and CPU embeddings,
  and uses the vLLM on the GPU host (started there with `make deploy VLLM_HOST=0.0.0.0`).
* **UI for other devices:** `make deploy API_HOST=0.0.0.0`. There is no sign-in, so use this only on a trusted network.
* Verified by copying only the committable files to an empty folder and running `make deploy` there: fresh venvs,
  services up, folder ingested, question answered, tests passing (3.5 min with warm package caches; a new machine also
  downloads ~4–6 GB of packages and models).

---

## 3. Using it: one page, no tabs, no sign-in

* **Documents (left).** Drag and drop one or many PDF/DOCX/TXT/MD files, or click to choose. Each file is parsed,
  chunked, embedded and indexed. The result shows the detected title, version and status, plus warnings (for example
  *"version not found in the document; recorded as unknown (not guessed). You can set it with Edit."*). Documents are
  listed **grouped by policy**, with every version and its badge (CURRENT / SUPERSEDED / DRAFT / UNKNOWN VERSION
  STATUS). Per document you can:
  * **Edit**: change title, version, effective date and status, and **"Version of"**: attach the document to another
    one as a version of the same policy (even with a different title), or split it out as a separate document.
    The current version is recomputed immediately.
  * **Open** the original file, or **Delete** it (its passages are removed from the index).
* **Ask (centre).** A chat thread. Each answer shows:
  * the main answer from the current version, with citation chips;
  * **"What each document / version says"**: a table with one row per document or version that answers
    differently (document, version, status badge, effective date, what it says, citation). This is where comparisons
    happen. There is no separate compare screen; ask *"compare X and Y"* or any question whose answer changed
    between versions;
  * version details, statements removed by the grounding check, and the disclaimer;
  * 👍 / 👎 feedback, and a box to add a clarification and **re-ask** (the feedback → LLM loop).
* **Evidence (right).** The cited passages of the selected answer, with the location and a link to open the
  original document (PDFs open at the cited page).
* **History** (header button): the audit trail.

---

## 4. Ingestion pipeline (FR-01, FR-02, FR-04 at ingestion time)

The web UI sends one or more multipart fields named `files` to `POST /documents`. The service processes each file independently. A mixed batch can contain both successes and errors, so check each entry in `results`.

| Step | What the code does | What to check |
|---|---|---|
| Identify the upload | `indexing.py` hashes the original bytes with SHA-256. The first 12 hex characters form the document ID after the `doc_` prefix. | An identical upload returns `duplicate=true`. Use Edit for metadata corrections. A renamed copy is still a duplicate. |
| Extract text | `ingestion.py` reads PDF pages with `pypdf`, walks paragraphs and tables in DOCX order with `python-docx`, and accepts TXT and Markdown. | A locked, unreadable or textless PDF gets a per-file error. Mixed PDFs warn about pages without readable body text. OCR is outside this pipeline. |
| Identify the policy | Header fields include title, version, effective date, status, owner and classification. Wrapped `Subject:` lines, `Rev. 4, dated …` and inline effective dates are recognised. | A revision date does not establish an effective date. Unclear approval stays unknown. Check `metadata_sources` and the warnings. |
| Group versions | The normalised title is the policy family. `version` is the revision label. `doc_id` identifies a specific file. | Set `version_of` to a prior document ID to join differently named versions. Edit with `version_of="none"` to separate one. |
| Make passages | `chunking.py` groups paragraphs, clauses and bullets within one heading path. | Click **Passages** beside the uploaded file or inspect `GET /documents/{doc_id}` for the text, section path, clause IDs and page range. DOCX cites headings and clauses because layout can change. |
| Index and register | Each chunk receives a deterministic UUID from the document ID and chunk index. Qdrant acknowledges batches of up to 64 points. The app then saves the original, registers it in SQLite and recalculates the family. | Failed writes trigger cleanup. Search filters both channels to registered IDs. This single-worker design uses a process lock for writes and does not provide a distributed transaction. |

For a single file, the form can override `title`, `version` and `effective_date`. The `status` and `version_of` fields apply to the whole batch. Title fallback order is user input, header, native title, short first line and filename. Review the family and approval in the UI before relying on a policy. A title or version edit refreshes both vectors with the same point IDs. Other edits update the payload and family labels.

### Keeping a rule and its exceptions together

Repeated short margin lines and page numbers can look like section headings. The PDF reader checks the first six and last two nonempty lines for repeated text on at least 60% of pages, with a minimum of two pages. It preserves the cover text and protects numbered rules and ordinary sentence endings. This heuristic can miss unusual layouts. Check the displayed passage against the PDF.

Chunks can cross a page boundary within the same section. They have a default ceiling of **180 words**. The packer starts a new chunk when that lets a complete clause and its bullets fit together. It prefers sentence boundaries, falls back to word windows for an oversized sentence and allows up to **30 words** of overlap. Zero disables overlap. Each split tracks its actual source pages. A bullet inherits its numbered clause, while a wrapped distance such as `3500 km` remains part of the sentence.

**Example from the two passenger-rights PDFs.** The subjects match, so revisions 3 and 4 share one family. Revision 4 has an effective date of 2023-02-15. Revision 3 says “FORTHWITH”, which supplies no exact calendar date. Neither document supplies an explicit approval field. Revision 4 is therefore marked `current_unverified` until a reviewer confirms its status. Clause 3.5.1 in revision 4 starts on page 6 and continues on page 7. The resulting passage includes both the domestic and international cases and cites `§3.5 Downgrading, clause 3.5.1, pp.6–7`.

### One point per chunk

| Field | Purpose |
|---|---|
| `dense` | Qwen3-Embedding-0.6B embeds `{title} ({version label}) - {section path}\n{chunk text}` for semantic matching. Qdrant uses cosine distance. |
| `sparse` | `lexical.py` indexes the section path, clause IDs, body and titles of up to 12 words. Long subjects stay in the payload and dense input so they do not dominate keyword matching across unrelated sections. |
| Payload | `doc_id`, `family`, `version`, `title`, `filename`, `sha256`, `owner`, `classification`, dates, status, version labels, file type, chunk index, section ID, title and path, clause IDs, page range and source text. |

**Five chunks produce five points**, each with two vectors. The sparse encoder case-folds text, removes common English words, folds simple plurals and keeps identifiers such as `3.5.1` and `DG-318` intact. It maps terms to stable 32-bit BLAKE2s indices. Hash collisions are possible. For frequency `tf` and indexed term count `L`, the BM25-style document weight is

`tf × (k1 + 1) / (tf + k1 × (1 − b + b × L / 100))`

Here `k1 = 1.2` and `b = 0.75`. The fixed 100-term reference length avoids rebuilding all documents when the corpus changes. Each distinct query term gets weight one. Qdrant applies collection-wide inverse document frequency with `Modifier.IDF`. No separate sparse model download or training is required.

### Existing installations

Back up the matching SQLite database, uploads and Qdrant data together before an upgrade. A new installation uses named vectors in `policy_chunks` by default. When the configured collection has a legacy unnamed dense vector, the app copies registered points to `<collection>_hybrid` and adds sparse vectors. The original collection stays intact. The copy preserves existing chunks, embeddings, IDs and metadata so old citations remain usable. Check the active collection with `GET /health`.

**To apply the new parser to old PDFs**, start with a fresh `DATA_DIR` and upload the originals there. For a remote Qdrant server also choose a fresh `QDRANT_COLLECTION`. Keep the previous data folder for the old audit history. Re-uploading the same bytes into the original registry will trigger deduplication. Use a separate directory and collection when switching between hash and Qwen embeddings, even when dimensions match.

---

## 5. Query pipeline (FR-02, FR-03, FR-05, FR-06)

`POST /query {question}` → `pipeline.ask`:

1. **Query embedding** with the Qwen3 instruction prefix
   (`Instruct: Given a question about company policies … retrieve the policy passages that answer it\nQuery: …`).
2. **Hybrid retrieval and ranking.** Qdrant searches up to 20 candidates per channel with the same document filter. If the query has no searchable terms, only dense retrieval runs. Merge identical point IDs and add `1 / (10 + rank)` for each channel in which a point appears, starting at rank 1. This is reciprocal rank fusion (RRF). For ordinary questions, a verified current passage in the same family and section may move ahead of a historical one when its fusion score is at least 90% as high and its cosine score is within 0.02 or better. Explicit historical and comparison questions skip this preference. The top 20 fused candidates enter the gate. There is no additional neural reranker.
   The API exposes `dense_rank`, `sparse_rank` and `fusion_score` separately. `score` remains cosine similarity, including for candidates found only by keyword search. The best score is the maximum cosine among retained candidates. A keyword match alone cannot bypass the evidence threshold.
3. **Relevance gate**: keep candidates with `score ≥ MIN_RELEVANCE` (**0.50**) and `≥ best − 0.15`, at most 6.
   If none survive:
   * if the question is very vague (≤2 content words) and the near misses come from ≥2 policies, the status is
     **`needs_clarification`** and the reply names them (*"What is the limit?"* → *"Which policy or situation do you
     mean - for example Information Security Policy, Code of Conduct, Travel and Expense Policy?"*);
   * otherwise the system **abstains without calling the LLM** (e.g. *mileage rate* vs the travel policy: best score 0.49).
4. **Version comparison** (§6): adds the same clause from the other versions of each retrieved document whenever its
   wording differs, plus version notes.
5. **Continuations and cross-references.** If a clause was too long to fit, fetch up to two adjacent pieces with matching clause IDs and section paths. Skip repeated overlap. Then follow references when present. If a kept passage refers to *"Annex A"* or *"section 4.2"*, that chunk of the same
   document is added (e.g. *"cities listed in Annex A … USD 260"* pulls in the Annex A list with London).
6. **Context budget**: at most `MAX_SOURCES = 8` passages. Continuations, version counterparts and cross-references take priority over
   low-ranked retrieved passages. `max_tokens` is sized from vLLM's `/tokenize` count, so the prompt plus the answer
   can fit the 4k context, subject to the size of the supplied passages.
7. **Grounded generation.** Sources are labelled `S1…Sn`, each with a header
   `title | version | effective date | [CURRENT / SUPERSEDED / DRAFT / UNKNOWN VERSION STATUS] | §section, clauses, page`.
   The system prompt (`app/prompts.py`) requires the model to:
   * answer only from the sources and cite every statement;
   * base the main answer on `[CURRENT]` sources;
   * **when versions of a document, or different documents, say different things, fill `comparisons`**: one item per
     point that differs, with one position per source (*source label + what it says*), including every differing
     version (current, superseded, draft), never hiding the other version's answer;
   * treat a version difference as `answered` + comparison (not a conflict), and use `conflict` only when two current
     documents disagree;
   * keep conditions attached to rules, combine a clause with the annex it refers to, flag unknown version status,
     abstain or ask one clarifying question when appropriate.

   vLLM guided decoding enforces the schema
   `{status, claims:[{statement, citations[]}], comparisons:[{aspect, positions:[{source, says}]}], clarifying_question, missing_evidence}`.
8. **Grounding verifier**:
   * **Claims** (`verify_claims`): must cite a supplied source; every number must appear in the cited text (or in the
     user's question, e.g. *"a purchase of USD 20,000"*); ≥30% of content words must come from the cited text. A claim
     citing only an old version without saying so is prefixed `[From superseded version]`.
   * **Comparison positions** (`verify_comparisons`): each position is checked against **its own** source with the
     same rules. A comparison is kept only if ≥2 verified positions from different documents/versions remain.
   * Rejected items are returned in `flags.dropped_*` and shown in the UI under "removed by the grounding check".
9. **Comparison safety nets (verbatim).** If the model's output does not show both sides:
   * *version difference detected but not reported* → the differing clause lines of each version are quoted verbatim
     from the diff, keeping only lines that share a word with the question (`origin: version-diff`);
   * *comparison question or conflict, with ≥2 documents cited but no comparison* → each cited document's
     best-matching clause line is quoted verbatim (`origin: verbatim-clauses`).

   Quoted text is grounded by construction, and the UI labels it as quoted.
10. **Conflict guard**: `conflict` is accepted only if current sources from **two different policies** are involved.
    Otherwise it becomes `answered` with the version comparison.
11. **Answer assembly + audit.** The answer text is the verified claims with `[S#]` labels, plus a
    *"What each document / version says"* block. Each citation carries the document, version, status, effective date,
    section, clauses, page, passage text, passage URL and file URL (`#page=N` for PDFs).

Statuses: `answered`, `conflict`, `insufficient_evidence`, `needs_clarification`, `error` (model server down; never a
silent fallback).

---

## 6. Version handling (FR-04)

### Which version is current (`versioning.recompute_family`, run on every upload, edit and delete)

Within a family:

1. **Eligible**: status `approved` or `unknown`, and an effective date not in the future.
2. Current = the eligible **approved** document with the latest `(effective_date, version number, upload sequence)`.
   If none is approved, the latest eligible one is current but marked **`current_unverified`**
   (`UNKNOWN VERSION STATUS`).
3. All others are `superseded`, `draft`, `retired` or `not_yet_effective`.
4. If two documents share the same version and date, the user is warned instead of a silent pick.

Example (eval corpus):

| Document | Metadata found | Version status |
|---|---|---|
| Travel and Expense Policy v1.0 | Status: Superseded, 2023-01-01 | SUPERSEDED |
| Travel and Expense Policy v2.0 | Approved, 2025-04-01 | CURRENT |
| Data Retention Standard v1.0 | Approved, 2024-02-01 | CURRENT |
| Data Retention Standard v1.1 | Draft, 2025-06-01 | DRAFT (newer but not approved) |
| Leave Policy | no version, date or status | UNKNOWN VERSION STATUS |

### At query time: every version's answer (`versioning.compare_versions`)

For each family among the retrieved passages that has 2+ versions:

1. Take up to two **anchor** passages (the best hit per section).
2. Find the same clause in the **reference version** (current, else the highest-ranked) and in each other version
   (up to `MAX_VERSIONS_COMPARED = 3`). Prefer matching heading text even if numbering moved. Within the same heading and number, prefer overlapping clause IDs. Other matches need word-sequence similarity of at least 0.35. This prevents revision 4’s new “Downgrading” section from being paired with revision 3’s unrelated section 3.5. A missing match does not prove that a rule was removed.
3. Diff each pair (`difflib`). When the similarity is below 0.97, both clauses go to the LLM and a version note is
   produced, e.g. *"Travel and Expense Policy: v1.0 (superseded, §4 …, p.2) differs from v2.0 (current, §4 …).
   Changed wording: '30' → '15'; 'Original' → 'Itemised'; …"*.

This is symmetric. Whether retrieval found the old version or the new one, the model sees **both** answers, so
the response can show them side by side. Identical clauses are not added, to save context.

---

## 7. Access control (FR-07)

This build has **no sign-in and no roles**: every uploaded document is visible to whoever uses the local UI.
The API binds to `127.0.0.1`, so only this machine can reach it, and request bodies and passages are not written to
the application log.

FR-07 (document-level visibility) is therefore **not implemented in this version**. To restore it: put the API
behind SSO, store `allowed_roles` per document, and add a payload filter on `allowed_roles` to the Qdrant query in
`store.VectorStore.search`. An earlier iteration did exactly this, with 0 leaks in its tests.

### Service-to-service authentication

The user side has no authentication. The backend services authenticate each other with one shared secret, the
**service key** (`.secrets/service_api_key`, generated on deploy, mode 0600, git-ignored; overridable with
`SERVICE_API_KEY`):

* **API → vLLM.** Every call (`/v1/models`, `/tokenize`, `/v1/chat/completions`) carries
  `Authorization: Bearer <service key>` (`app/config.auth_headers`, used by `app/llm.py` and `/health`). vLLM is
  started with `--middleware vllm_service_auth.ServiceAuthMiddleware` (`scripts/vllm_service_auth.py`), which compares
  SHA-256 digests in constant time and returns **401 on every route except `/health`**, the liveness probe. It refuses
  to start without a key. vLLM's own `VLLM_API_KEY` check (which only covers `/v1/*`) is also set, as a second layer.
* **API → OpenAI-compatible embedding server** (`EMBED_BACKEND=openai`): the same Bearer header (`EMBED_API_KEY`).
* **API → Qdrant server** (`QDRANT_URL`): Qdrant's `api-key` header (`QDRANT_API_KEY`).
* **Tooling → vLLM** (Makefile warm-up and remote check, eval LLM judge): the same Bearer header. The Makefile passes
  it as a curl header file, so the key never appears in a command line.

Verified on the running deployment: without a key or with a wrong key, `/v1/models`, `/tokenize`, `/metrics` and
`/version` return 401; with the key, 200; `/health` stays open; the key does not appear in any process's argv; and a
full question → answer run through the API works with authentication on. Tests: `tests/test_service_auth.py`.

---

## 8. Feedback and audit (FR-08)

* `queries` table: id, timestamp, kind, question, parent query (clarification follow-ups), status, answer, citations,
  **all passages given to the model with scores**, version notes, flags (dropped claims/positions, fallbacks),
  model ids, retrieval configuration snapshot, latency.
* `feedback` table: rating (`up` / `down` / `neutral`), comment, clarification, follow-up query id.
* **Feedback → LLM loop**: a clarification re-runs `question + "(Clarification from the user: …)"` through the full
  pipeline, linked via `parent_query_id`.
* `GET /audit`, `GET /audit/{id}`, `GET /stats`. The UI shows them under **History**.
* Reproducibility: temperature 0, a fixed seed, and model ids plus configuration recorded per query. The exact
  passages given to the model are stored, so any answer can be checked against its recorded sources.

---

## 9. API summary

| Method & path | Purpose |
|---|---|
| `GET /` | Web UI |
| `GET /health` | Index size, backends, vLLM reachability |
| `POST /documents` (multipart: `files` ×N; optional `title, version, effective_date` for a single file; `status`, `version_of`) | Upload and index |
| `GET /documents`, `GET /documents/{id}`, `GET /documents/{id}/file` | Registry with version status, chunks, original file |
| `PATCH /documents/{id}` `{title?, version?, effective_date?, status?, version_of?}` | Edit metadata / regroup versions, then recompute current versions |
| `DELETE /documents/{id}` | Remove a document and its passages, then recompute its family |
| `GET /chunks/{chunk_id}` | A cited passage |
| `POST /query` `{question, top_k?}` | Grounded Q&A with per-version / per-document comparison |
| `POST /feedback` `{query_id, rating, comment?, clarification?}` | Feedback, with an optional re-ask |
| `GET /audit`, `GET /audit/{id}`, `GET /stats` | Audit trail |

---

## 10. Evaluation (FR-09)

The evaluation uses a **synthetic corpus kept only for evaluation** (`eval/corpus/`, generated by
`eval/make_corpus.py`): 9 policies in PDF/DOCX/TXT, including two versions of the Travel policy, an approved and a
draft Data Retention Standard, a Leave Policy with no version metadata, and two current policies with different gift
limits. `make eval` starts a **temporary separate API instance** (port 8100, temporary data folder) that shares only
the vLLM server. It uploads that corpus, runs `eval/eval_set.json` and deletes the instance. Your own index is never touched.

`eval/eval_set.json` has 24 questions: direct (9), version (5), unknown-version (1), comparison (2), conflict (1),
clarification (1), unanswerable (5). Each question has a reference answer, labelled evidence (document + section +
version), required facts, outdated values that must not be stated as current, and, for 8 questions, the
documents/versions that **must appear side by side** in the answer.

| Metric | Definition |
|---|---|
| Retrieval hit@k / recall@k / precision@k / MRR | over raw ranked candidates (before the gate), matched on document + section (+ version) |
| Citation precision / recall | cited passages that are labelled evidence (incl. the other version's clause the answer must show) / labelled evidence cited |
| Grounded-answer accuracy | answered, required facts present, no forbidden strings, outdated values in the main answer marked as superseded/draft |
| **Different answers surfaced** | every expected document+version appears as a position in the answer's comparison |
| Claim groundedness | share of generated claims that passed the verifier |
| Abstention precision / recall / F1, false-abstention rate | unanswerable vs answerable questions |

### Testing the hybrid index

Run `python -m pytest -q tests` for the offline API suite. Run `python eval/compare_retrieval.py` with the default Qwen encoder for a retrieval-only comparison on the same newly parsed corpus. This script creates a temporary embedded index and never calls the generation model. The comparison uses the six highest-ranked candidates before relevance gating. Only questions with labelled evidence are included.

On the nine bundled documents, the CPU Qwen3-Embedding-0.6B run produced the following results. Both modes used the same improved parser and chunks. The hybrid mode includes the near-tie version rule.

| Retrieval mode | First result matched | Hit@6 | Recall@6 | MRR@6 |
|---|---:|---:|---:|---:|
| Dense cosine only | 16/19 | 1.0000 | 1.0000 | 0.9211 |
| Dense + BM25-style sparse + version preference | 19/19 | 1.0000 | 1.0000 | 1.0000 |

The gain came from ranking the approved version first on three questions. This small development set helped tune the ranking. It measures passage retrieval, and does not establish answer accuracy on unseen documents. The two separate DGCA PDFs produced 27 and 28 points. Queries about international downgrading and denied boarding returned the expected section first. An unrelated dental appointment question was rejected by the relevance gate. These PDF checks used embedded Qdrant and extractive answer mode.

### End-to-end results of the hybrid build (Qwen3-Embedding-0.6B on CPU + Qwen3-4B-AWQ on vLLM, RTX 2050)

Re-run with `make eval` after merging the hybrid ingestion and retrieval changes. Full per-question table:
`eval/report.md`. Raw responses: `eval/results.json`. The previous dense-only build is shown for comparison.

| Metric | Hybrid build | Dense-only build |
|---|---|---|
| Overall accuracy (every check passed) | **1.0** (24 / 24) | 1.0 (24 / 24) |
| Retrieval hit@6 / recall@6 / MRR (19 questions with labelled evidence) | **1.0 / 1.0 / 1.0** | 1.0 / 1.0 / 0.92 |
| Retrieval precision@6 | 0.20 (by construction: ~1 relevant section among 6 candidates; the gate and the model filter the rest) | 0.20 |
| Citation precision / recall | **0.947 / 1.0** | 0.947 / 1.0 |
| Grounded-answer accuracy (answerable questions) | **1.0** | 1.0 |
| **Different answers across versions/documents surfaced** | **1.0** (8 / 8: 7 by the model, 1 by the verbatim fallback) | 1.0 (7 + 1) |
| Claim groundedness | **0.941** (32 kept, 2 dropped by the verifier) | 0.879 (29 kept, 4 dropped) |
| Abstention precision / recall / F1 | **1.0 / 1.0 / 1.0** | 1.0 / 1.0 / 1.0 |
| False-abstention rate | 0.0 | 0.0 |
| Relevance-gate margin (`make calibrate`): lowest answerable vs highest unanswerable best score | **0.553 vs 0.489** | 0.524 vs 0.489 |
| Latency p50 / p95 | 3.5 s / 7.1 s (answers with comparisons are longer; gate-level abstentions < 1 s) | 3.4 s / 7.4 s |

### How the evaluation drove the design

| Iteration | Result | What failed → change made |
|---|---|---|
| Offline baseline (hash embeddings, extractive stand-in) | 0.77 | Shows what the real models add |
| Real models, first run | 0.885 | Verifier rejected a number from the question → allow question numbers. Annex A city list not retrieved → **cross-reference expansion**. Conditional gift rules collapsed → prompt rule to keep conditions |
| + vague-question clarification | 0.963 | C03 (gift limits) still collapsed to one value |
| **Comparison redesign** (comparisons inside answers; every version fetched; per-position verification) | 0.958 | C03 now passes: both rules are shown side by side. C02 answered correctly in prose but without a comparison table → **verbatim comparison fallback** |
| Dense-only final | **1.0** | Citation precision 0.76 → 0.95 after labelling the other version's clause as valid evidence (`also_relevant`): showing it is now required behaviour |
| **Hybrid ingestion + retrieval** (BM25 sparse vectors, RRF, current-version tie-break, PDF margin cleanup, clause-aware chunking, continuations) | **1.0** | Retrieval MRR 0.92 → 1.0 (approved version ranked first on 3 more questions); claim groundedness 0.879 → 0.941; wider gate margin |

### Failure analysis and near misses

* **The verifier caught a wrong statement (N04).** The model wrote *"The current version (v2.0) … is superseded by
  v1.0"*, which is backwards. It was dropped because "1.0" is not in the cited source. In the same answer, two
  comparison rows attributed to the wrong source were also dropped. The final answer only contains the supported
  parts (written approval by department head and Finance Director in v2.0 vs Finance Director only in v1.0).
* **D10, over-answering** ("how long must financial records be retained?"): the answer is correct (7 years), but it also
  lists email (3 years, draft 2 years) and CCTV retention, because the whole §1 clause list and its draft counterpart
  are in context. Every extra claim is grounded and cited, so no check fails, but a reader gets more than they asked
  for. A prompt rule to answer only the asked point, or a relevance filter on claims, would tighten this.
* **C01** ("compare the claim deadline between v1 and v2"): in the dense-only build, the model gave claims without
  citations and they were dropped. In the hybrid build its claims cite both versions and nothing is dropped.
* **D08, a subtle wording error that passed.** The answer *"USD 260 [§3.3 + Annex A]"* is correct, but the comparison
  row for v1.0 reads *"USD 180 per night in high-cost cities, including London"*. v1.0 has no high-cost-city rule;
  it sets a flat USD 180. The number is real, so the lexical verifier accepted it. This is the main weakness of a
  lexical verifier (§13).
* **C02** needed the verbatim fallback: the model's prose answer (USD 50 vs USD 100) was right, but it left
  `comparisons` empty.

### Worked examples (from the final evaluation run)

**1. Different answers in two versions of one document.** *"When must travel expense claims be submitted?"*
```
status: answered                                                       (7.4 s)
Travel expense claims must be submitted within 15 days of trip completion. [S1]
Travel expense claims submitted after 15 days require a written justification and approval by the department head. [S1]

What each document / version says:
- deadline:
    Travel and Expense Policy v2.0 (current):    15 days [S1]
    Travel and Expense Policy v1.0 (superseded): 30 days [S2]
- receipt requirement:
    Travel and Expense Policy v2.0 (current):    itemised receipts [S1]
    Travel and Expense Policy v1.0 (superseded): original receipts [S2]
- late claims policy:
    v2.0 (current):    require written justification and approval by department head [S1]
    v1.0 (superseded): may be rejected at discretion of Finance Department [S2]
[S1] Travel and Expense Policy v2.0 §4 Expense Claims, clauses 4.1–4.3
[S2] Travel and Expense Policy v1.0 §4 Expense Claims, clauses 4.1–4.3, p.2
```

**2. Approved vs draft.** *"How long are emails retained?"*
```
Emails must be retained for 3 years [S1]   [Source status: draft] Emails must be retained for 2 years [S3] …
What each document / version says:
- email retention period:  Data Retention Standard v1.0 (current): 3 years [S1]  |  v1.1 (draft): 2 years [S3]
- disposal period:         Data Retention Standard v1.0 (current): 90 days [S2]  |  v1.1 (draft): 60 days [S4]
```

**3. Two different policies disagree.** *"What is the maximum value of a gift I can accept from a vendor?"*
```
The maximum value of a gift that can be accepted from a vendor is USD 50 according to Procurement Policy. [S1]
However, the Code of Conduct allows employees to accept gifts up to USD 100 per gift. [S2]
What each document / version says:
- maximum gift value:  Procurement Policy v2.1 (current): USD 50 [S1]  |  Code of Conduct v4.0 (current): USD 100 [S2]
```

**4. Cross-document comparison (verbatim fallback).** *"How do the gift limits in the Code of Conduct compare with the Procurement Policy?"*
```
The Procurement Policy allows gifts up to USD 50, while the Code of Conduct allows gifts up to USD 100. [S1, S2]
What each document / version says (quoted verbatim from the cited clauses):
  Procurement Policy v2.1: "2.1 Employees involved in vendor selection must not accept gifts from vendors with a value exceeding USD 50."
  Code of Conduct v4.0:    "2.1 Employees may accept gifts from business partners with a value of up to USD 100 per gift."
```

**5. Unanswerable, with similar wording.** *"What is the mileage reimbursement rate for using my personal car on business trips?"*
```
status: insufficient_evidence (0.8 s, no LLM call)
The uploaded documents do not establish this. No passage in the uploaded documents is relevant enough to answer this
(best match score 0.49 < threshold 0.50). Please check the relevant policy or ask the policy owner.
```

**6. Unknown version status.** *"How many days of paid annual leave do full-time employees get?"* →
*"[Source status: unknown version status] Full-time employees are entitled to 20 days of paid annual leave per
calendar year. [S1]"* (Leave Policy, unversioned), with the flag `unknown_version_status`.

**7. Vague question → clarification → re-ask.** *"What is the limit?"* → *"Your question is quite general. Which policy
or situation do you mean - for example Travel and Expense Policy, Information Security Policy, Code of Conduct?"*
Typing *"the per-night hotel limit for business travel"* in the answer's re-ask box sends it as feedback and re-runs
the pipeline as a linked follow-up.

---

## 11. Requirement coverage

| ID | Requirement | Where |
|---|---|---|
| FR-01 | PDF / DOCX / TXT ingestion with title, version, effective date | `ingestion.py`, `POST /documents` (multi-file), metadata edit `PATCH /documents/{id}` |
| FR-02 | Chunk, index, retrieve | `chunking.py`, `indexing.py`, `store.py`, `pipeline.ask` |
| FR-03 | Grounded answers with document + section/page citations | `prompts.py`, `verify_claims`, citation chips + evidence panel |
| FR-04 | Prefer current approved versions, flag conflicts / unknown status | `versioning.py` (registry + every-version comparison), status badges, `version_change` / `unknown_version_status` / `conflict` flags |
| FR-05 | Compare policy excerpts or versions | **Inside the answers**: `comparisons` (model, verified per position) + verbatim fallbacks; ask "compare …" or any question whose answer differs |
| FR-06 | Abstain or clarify | Relevance gate, vague-question clarification, model statuses, verifier, re-ask with clarification |
| FR-07 | Access controls | **Removed by request** (no sign-in / roles); see §7 for how to restore it |
| FR-08 | Feedback and audit | `audit.py`, `POST /feedback`, History drawer |
| FR-09 | Evaluation metrics | `eval/run_eval.py` (isolated), `eval/report.md` |

---

## 12. Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_URL`, `LLM_MODEL` | `http://127.0.0.1:8001`, `qwen3-4b` | vLLM endpoint and served model name |
| `VLLM_MODEL`, `VLLM_PROFILE` | `Qwen/Qwen3-4B-AWQ`, `auto` | model; GPU profile `auto` / `small` / `large` |
| `MAX_LEN`, `KV_CACHE_BYTES`, `GPU_UTIL`, `MAX_SEQS` | small: 4096, 640000000, –, 2 · large: 8192, –, 0.85, 8 | `scripts/run_vllm.sh` tuning |
| `API_HOST`, `VLLM_HOST` (make) | `127.0.0.1` | `0.0.0.0` to serve other devices |
| `EMBED_BACKEND`, `EMBED_MODEL`, `EMBED_DEVICE` | `st`, `Qwen/Qwen3-Embedding-0.6B`, `cpu` | `openai` = an `/v1/embeddings` server at `EMBED_URL`; `hash` = offline tests |
| `LLM_BACKEND` | `vllm` | `extractive` = offline deterministic stand-in (tests) |
| `QDRANT_URL` | empty | empty = embedded Qdrant in `storage/qdrant` |
| `TOP_K`, `CANDIDATE_K`, `MAX_SOURCES`, `MAX_VERSIONS_COMPARED` | 6, 20, 8, 3 | retrieval and context budget |
| `MIN_RELEVANCE`, `RELATIVE_CUTOFF` | 0.50, 0.15 | relevance gate (`make calibrate`) |
| `MIN_CLAIM_SUPPORT` | 0.30 | verifier lexical-support threshold |
| `VERSION_CHANGE_THRESHOLD` | 0.97 | similarity below which two versions of a clause count as different |
| `CHUNK_MAX_WORDS`, `CHUNK_OVERLAP_WORDS` | 180, 30 | chunking |

---

## 13. Limitations and next steps

* **Lexical verifier.** It catches invented numbers, wrong source labels and unrelated wording, but not a
  mis-description that reuses real numbers (D08: *"USD 180 … in high-cost cities"* for a version with no such rule).
  An NLI/entailment check per claim and per comparison position would be stronger.
* **Small model.** Qwen3-4B (4-bit) sometimes answers in prose instead of filling `comparisons` (covered by the
  verbatim fallback) or gives uncited claims (dropped). A larger model on a bigger GPU would reduce both.
* **Version grouping depends on titles** unless the user sets "Version of". Two versions with quite different titles
  are treated as separate policies until grouped by hand.
* **Hybrid retrieval** uses local rank fusion. A future cross-encoder could rerank a small candidate pool at additional latency. The cosine gate can still exclude a rare exact term with weak semantic support.
* **Relevance threshold** was calibrated on the synthetic eval set, with a small margin (0.489 vs 0.553). Run
  `make calibrate` with questions about your own documents.
* **Original build latency**: 2–4 s for simple answers and 5–10 s when versions are compared (longer output), on the RTX 2050.
* **No access control** (§7). Embedded Qdrant is single-process (one API worker), and the eval instance
  uses a second process.
* **Metadata** relies on header patterns, file properties and user review. Scanned PDFs need OCR (out of scope).
* **Deployment**: local only. The diagram's AWS UI would need a GPU host for vLLM, a Qdrant server (`QDRANT_URL`), TLS and SSO.
* **Evaluation set**: 24 synthetic questions show behaviour but don't give statistical confidence.

---

## 14. Project layout

```
app/
  main.py          FastAPI routes + UI hosting (no auth)
  config.py        all settings (env-overridable)
  ingestion.py     PDF/DOCX/TXT parsing, metadata extraction, family keys
  chunking.py      section/clause-aware chunking with page tracking
  embeddings.py    Qwen3-Embedding-0.6B (sentence-transformers | OpenAI-compatible | hash)
  indexing.py      ingest pipeline, metadata edits / regrouping, delete
  lexical.py       BM25-style sparse encoding and identifier handling
  store.py         SQLite registry, hybrid Qdrant search, rank fusion and legacy copy
  versioning.py    current-version selection, every-version clause comparison and diffs
  prompts.py       system prompt + JSON schema (claims + comparisons)
  llm.py           vLLM client (guided JSON, context-sized output) | extractive stand-in
  pipeline.py      ask(): retrieval → gate → versions → x-refs → LLM → verifiers → fallbacks → audit
  audit.py         audit log and feedback
  static/index.html  single-page UI: documents | chat | evidence | history
Makefile           make deploy | ingest DIR= | down | status | logs | test | eval | reset
scripts/           ingest_dir.py, download_models.py, run_vllm.sh, run.sh, reset_index.sh
eval/              corpus/ (eval-only synthetic policies), make_corpus.py, eval_set.json, isolated.py,
                   run_eval.py, calibrate.py, report.md, results.json
tests/             test_offline.py (19 tests, hash embedder + extractive stand-in, no GPU)
requirements.txt, requirements-vllm.txt
```
