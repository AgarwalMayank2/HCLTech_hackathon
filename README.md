# Policy Document Q&A and Compliance Evidence Assistant

HCLTech hackathon, Use Case 2. Upload your policy documents (PDF, DOCX, TXT, MD) and ask questions. Answers cite
the exact document, version and section. When versions of a policy, or different policies, give different answers,
the response shows what each one says. When the documents don't support an answer, the assistant abstains.
Everything runs locally: Qwen3-4B on vLLM, Qwen3-Embedding-0.6B, Qdrant and FastAPI. No cloud services, no Docker.

Full design, evaluation and limitations: **[PIPELINE.md](PIPELINE.md)**.

## Test ingestion on Windows with Command Prompt

Open **CMD** in the extracted project folder containing `app` and `requirements.txt`. These commands use Python 3.12, Qwen embeddings on the CPU, embedded Qdrant and the built-in extractive answer mode. The extractive mode quotes passages for testing. The full generative setup is covered below.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-demo.txt
set "EMBED_BACKEND=st"
set "LLM_BACKEND=extractive"
set "DATA_DIR=storage-demo"
set "QDRANT_URL="
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [the app](http://127.0.0.1:8000) after startup. The first run downloads Qwen3-Embedding-0.6B. Upload the sample travel PDF and DOCX from `eval/corpus` and ask **When must travel expense claims be submitted?** Click **Passages** beside either file to inspect the indexed text. Check version 2.0 and the older deadline in the answer. The API at [Swagger UI](http://127.0.0.1:8000/docs) accepts one or more `files` through `POST /documents`. This project has no upload secret or sign-in. Keep it on localhost.

To test without downloading model weights, set `EMBED_BACKEND=hash` and use a separate `DATA_DIR=storage-hash` before starting the server. Hash mode only tests the plumbing. Do not mix hash and Qwen embeddings in the same index.

**Upgrading from the original project** — see [the migration notes](PIPELINE.md#existing-installations). Existing dense points gain a sparse vector in a separate collection. Upload the originals into a fresh data directory to get the new page and clause boundaries.

## Requirements for the full Linux deployment

| | |
|---|---|
| OS | Linux (vLLM and the service scripts are Linux-only) |
| GPU | NVIDIA GPU with a working driver and ≥ 3.3 GB free VRAM (tested on a 4 GB RTX 2050). Without a GPU, see *Running across devices* |
| Python | 3.10 – 3.13, with `venv` (Debian/Ubuntu: `sudo apt install python3-venv`) |
| Tools | `make`, `curl`, `setsid`, `nohup` (standard on Linux) |
| Disk / network | ~15 GB free; internet on the first run to download Python packages and the models from Hugging Face (~4 GB) |

`make deploy` checks all of this first (`make preflight`) and says what is missing.

## Quickstart

```bash
git clone <this repo> && cd HCLTech_hackathon
make deploy            # first run: installs venvs + downloads models (several minutes), then starts everything
```

Open **http://127.0.0.1:8000**, drag your documents into the left panel and ask questions. The index starts
empty; only documents you upload are used. To load a whole folder: `make ingest DIR=/path/to/your/policies`.

| Command | |
|---|---|
| `make deploy` | Check the machine, install, download models, start vLLM + API (idempotent) |
| `make status` / `make logs` / `make down` | Show / tail / stop the services |
| `make ingest DIR=...` | Upload every PDF/DOCX/TXT/MD in a folder |
| `make test` | Offline tests (no GPU or models needed) |
| `make eval` | Evaluation on the synthetic eval corpus in a separate temporary instance → `eval/report.md` |
| `make eval-d3m-offline` / `make eval-d3m` | Stage-by-stage evaluation on a real regulation (DGCA CAR, 77 gold questions): parsing, chunking, retrieval@k, gate / end to end → `eval/d3m/reports/`. See [eval/d3m/README.md](eval/d3m/README.md) |
| `make reset` | Stop and delete the index, audit log and uploaded files |
| `make help` | All targets |

The vLLM settings adapt to the GPU: with less than 10 GB free it uses the tested small-GPU profile (4k context);
with more, an 8k context with CUDA graphs. Override with `VLLM_PROFILE=small|large`, or with `MAX_LEN`,
`KV_CACHE_BYTES`, `GPU_UTIL`, `MAX_SEQS` (see `scripts/run_vllm.sh`). Ports: `make deploy API_PORT=9000 VLLM_PORT=9001`.

## Running across devices

* **Machine without a GPU, using another machine's GPU.** On the GPU machine:
  `make deploy VLLM_HOST=0.0.0.0`. On the other machine, use **the GPU machine's service key** (see *Service-to-service
  security*): copy its `.secrets/service_api_key` file, or set `SERVICE_API_KEY`, then
  `make deploy LLM_URL=http://<gpu-machine>:8001`. Only the API, UI and embeddings run locally (embeddings run on the CPU).
* **Opening the UI from other devices:** `make deploy API_HOST=0.0.0.0`, then browse to `http://<this-machine>:8000`.
  ⚠ There is **no sign-in**: anyone who can reach the port can read, upload and delete documents. Use this only on a
  trusted network, or put it behind a VPN or a reverse proxy with authentication.

Each machine keeps its own index under `storage/`, which is not in git. Documents are not synced between devices.

## Service-to-service security

Users of the UI and API need **no credentials**. Authentication applies only between the backend services:

| Call | How it is authenticated |
|---|---|
| API → vLLM (LLM server) | `Authorization: Bearer <service key>` on every request. vLLM runs with `scripts/vllm_service_auth.py`, which returns **401 on every route except `/health`**. That includes `/tokenize`, `/metrics` and `/version`, which vLLM's built-in `--api-key` check leaves open |
| API → embedding server (`EMBED_BACKEND=openai`) | Same Bearer header (`EMBED_API_KEY`, defaults to the service key) |
| API → Qdrant server (`QDRANT_URL`) | Qdrant's own `api-key` header (`QDRANT_API_KEY`) |
| Makefile warm-up / checks, eval LLM judge → vLLM | Same Bearer header |

* **The key** is generated on first `make deploy` (or `make secrets`) into `.secrets/service_api_key`: 256 random bits,
  file mode `0600`, directory `0700`, git-ignored. `SERVICE_API_KEY` in the environment overrides it. The key is passed
  through environment variables and curl header files, never on a command line, so it doesn't appear in `ps`.
* **A machine whose API uses this GPU's vLLM needs the same key.** A wrong or missing key gives a clear "service
  credentials rejected" error in `/health` and in answers.
* **Across machines the key travels over plain HTTP.** Use a trusted network, a VPN or an SSH tunnel, or start vLLM with
  TLS (`VLLM_EXTRA_ARGS="--ssl-keyfile … --ssl-certfile …"` and an `https://` `LLM_URL`).
* **To rotate the key:** delete `.secrets/service_api_key` and run `make down && make deploy`. Copy the new key to any
  other machine that uses this GPU.

## Layout

`app/` service code · `app/static/index.html` UI · `scripts/` run/ingest helpers · `eval/` evaluation
(synthetic corpus, question set, harness, latest report) · `tests/` offline tests · `PIPELINE.md` documentation.
