#!/usr/bin/env bash
# Start the FastAPI app on http://127.0.0.1:8000 (start scripts/run_vllm.sh first, in another terminal).
# Users need no credentials. The API itself authenticates to the backend services with the shared service key.
set -euo pipefail
cd "$(dirname "$0")/.."
SERVICE_API_KEY="$(scripts/service_key.sh)"
export SERVICE_API_KEY
if ! curl -sf "${LLM_URL:-http://127.0.0.1:8001}/health" >/dev/null; then
  echo "warning: vLLM is not reachable at ${LLM_URL:-http://127.0.0.1:8001} - questions will return status 'error' until it is up"
fi
exec .venv/bin/uvicorn app.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
