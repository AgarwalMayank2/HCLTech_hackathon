#!/usr/bin/env bash
# Start the FastAPI app on http://127.0.0.1:8000 (start scripts/run_vllm.sh first, in another terminal).
set -euo pipefail
cd "$(dirname "$0")/.."
if ! curl -sf "${LLM_URL:-http://127.0.0.1:8001}/v1/models" >/dev/null; then
  echo "warning: vLLM is not reachable at ${LLM_URL:-http://127.0.0.1:8001} - questions will return status 'error' until it is up"
fi
exec .venv/bin/uvicorn app.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
