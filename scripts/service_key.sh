#!/usr/bin/env bash
# Print the shared secret used for service-to-service calls (API -> vLLM, API -> embedding / Qdrant servers).
#
# Precedence: $SERVICE_API_KEY if set, else the key file .secrets/service_api_key, which is created on first use
# (random 256-bit, file mode 0600, directory 0700, git-ignored). Users of the UI/API never need this key.
# To let another machine use this GPU's LLM server, give it the same key: copy the file, or set SERVICE_API_KEY.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "${SERVICE_API_KEY:-}" ]; then
  printf '%s' "$SERVICE_API_KEY"
  exit 0
fi
f=".secrets/service_api_key"
if [ ! -s "$f" ]; then
  mkdir -p .secrets
  chmod 700 .secrets
  (umask 077 && python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$f")
fi
tr -d '\n' < "$f"
