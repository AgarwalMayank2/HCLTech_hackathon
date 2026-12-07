#!/usr/bin/env bash
# Delete the local index, registry, audit log and uploaded copies (stop the API first).
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf storage/qdrant storage/app.db storage/uploads
echo "Index reset: no documents. Upload in the UI or run: make ingest DIR=/path/to/your/policies"
