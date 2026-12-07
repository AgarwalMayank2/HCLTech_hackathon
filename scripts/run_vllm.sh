#!/usr/bin/env bash
# Serve Qwen3-4B (official AWQ 4-bit checkpoint) with vLLM's OpenAI-compatible server (default 127.0.0.1:8001).
#
# The GPU profile is chosen from the FREE GPU memory (override with VLLM_PROFILE=small|large):
#   small  (3.3-10 GB free, e.g. a 4 GB laptop GPU such as an RTX 2050): 4k context, eager mode (no CUDA-graph
#          memory), max 2 sequences, and an explicit 0.6 GiB KV cache (~4.3k tokens). The utilisation-based budget
#          leaves 0 bytes for the KV cache after the 2.5 GiB of weights on a 4 GB card, so it is sized directly.
#   large  (>= 10 GB free): 8k context, CUDA graphs, 85% of GPU memory, max 8 sequences.
# Every value can still be overridden: MAX_LEN, KV_CACHE_BYTES, GPU_UTIL, MAX_SEQS, VLLM_EXTRA_ARGS.
# VLLM_HOST=0.0.0.0 serves the model to other machines (e.g. a laptop without a GPU running only the API).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${VLLM_MODEL:-Qwen/Qwen3-4B-AWQ}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found: vLLM needs an NVIDIA GPU with CUDA drivers."
  echo "On a machine without a GPU, run the API only and point it at a vLLM server elsewhere:"
  echo "  make deploy LLM_URL=http://<gpu-host>:8001"
  exit 1
fi
GPU_INDEX="${CUDA_VISIBLE_DEVICES:-0}"; GPU_INDEX="${GPU_INDEX%%,*}"
FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_INDEX" | head -1 | tr -d ' ')

PROFILE="${VLLM_PROFILE:-auto}"
if [ "$PROFILE" = auto ]; then
  if [ "$FREE_MB" -ge 10000 ]; then PROFILE=large
  elif [ "$FREE_MB" -ge 3300 ]; then PROFILE=small
  else
    echo "Only ${FREE_MB} MiB of GPU memory is free; Qwen3-4B-AWQ needs about 3.3 GiB (2.5 GiB weights + KV cache)."
    echo "Free GPU memory (close other GPU programs) or use a remote vLLM: make deploy LLM_URL=http://<gpu-host>:8001"
    exit 1
  fi
fi
case "$PROFILE" in
  small) ARGS=(--max-model-len "${MAX_LEN:-4096}" --kv-cache-memory "${KV_CACHE_BYTES:-640000000}"
               --max-num-seqs "${MAX_SEQS:-2}" --enforce-eager) ;;
  large) ARGS=(--max-model-len "${MAX_LEN:-8192}" --gpu-memory-utilization "${GPU_UTIL:-0.85}"
               --max-num-seqs "${MAX_SEQS:-8}") ;;
  *) echo "VLLM_PROFILE must be auto, small or large"; exit 2 ;;
esac
echo "vLLM profile: $PROFILE (${FREE_MB} MiB GPU memory free on GPU $GPU_INDEX)"

# Service-to-service auth: every route except /health needs "Authorization: Bearer <service key>".
# The key goes through the environment (not argv, which other local users could read with `ps`).
SERVICE_API_KEY="$(scripts/service_key.sh)"
export SERVICE_API_KEY
export VLLM_API_KEY="$SERVICE_API_KEY"   # vLLM's own /v1 check as a second layer
export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
echo "service authentication: enabled (all routes except /health)"

# shellcheck disable=SC2086  # VLLM_EXTRA_ARGS is intentionally word-split
exec .venv-vllm/bin/vllm serve "$MODEL" \
  --served-model-name "${LLM_MODEL:-qwen3-4b}" \
  --host "${VLLM_HOST:-127.0.0.1}" --port "${VLLM_PORT:-8001}" \
  --seed 42 \
  --middleware vllm_service_auth.ServiceAuthMiddleware \
  "${ARGS[@]}" \
  ${VLLM_EXTRA_ARGS:-}
