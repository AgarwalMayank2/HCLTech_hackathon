"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default):
    return os.getenv(name, str(default))


def auth_headers(key: str) -> dict:
    """Headers for an authenticated service-to-service call (empty when no key is configured)."""
    return {"Authorization": f"Bearer {key}"} if key else {}


def _service_key() -> str:
    """Shared secret for service-to-service calls: $SERVICE_API_KEY, else .secrets/service_api_key (created by
    scripts/service_key.sh on deploy). Empty when neither exists (e.g. offline tests)."""
    key = os.getenv("SERVICE_API_KEY", "").strip()
    if key:
        return key
    f = BASE_DIR / ".secrets" / "service_api_key"
    return f.read_text().strip() if f.is_file() else ""


class Settings:
    # --- storage -----------------------------------------------------------
    data_dir = Path(_env("DATA_DIR", BASE_DIR / "storage"))
    uploads_dir = data_dir / "uploads"
    qdrant_path = data_dir / "qdrant"          # embedded (on-disk) Qdrant
    qdrant_url = _env("QDRANT_URL", "")        # set to e.g. http://localhost:6333 to use a Qdrant server
    collection = _env("QDRANT_COLLECTION", "policy_chunks")
    sqlite_path = data_dir / "app.db"          # document registry + audit log + feedback

    # --- service-to-service authentication (backend only; the UI/API itself needs no credentials) -----------
    # Sent as "Authorization: Bearer <key>" to vLLM and to an OpenAI-compatible embedding server; each can be
    # overridden separately. Qdrant servers use their own key (sent in the "api-key" header) only if set.
    service_api_key = _service_key()
    llm_api_key = _env("LLM_API_KEY", service_api_key)
    embed_api_key = _env("EMBED_API_KEY", service_api_key)
    qdrant_api_key = _env("QDRANT_API_KEY", "")

    # --- models ------------------------------------------------------------
    # Generation: Qwen3-4B (AWQ 4-bit) served by vLLM's OpenAI-compatible server (scripts/run_vllm.sh)
    llm_url = _env("LLM_URL", "http://127.0.0.1:8001")
    llm_model = _env("LLM_MODEL", "qwen3-4b")          # vLLM --served-model-name
    llm_max_tokens = int(_env("LLM_MAX_TOKENS", 1024))
    llm_timeout_s = float(_env("LLM_TIMEOUT_S", 300))
    llm_seed = int(_env("LLM_SEED", 42))
    # Embeddings: Qwen3-Embedding-0.6B in-process with sentence-transformers (CPU by default: the 4 GB GPU is
    # fully used by vLLM). EMBED_BACKEND=openai sends them to an OpenAI-compatible /v1/embeddings server instead.
    embed_model = _env("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    embed_device = _env("EMBED_DEVICE", "cpu")
    embed_url = _env("EMBED_URL", "http://127.0.0.1:8002")
    # Offline deterministic stand-ins used by tests:
    #   EMBED_BACKEND=hash       -> hashed bag-of-words vectors
    #   LLM_BACKEND=extractive   -> copies the best supporting sentence (no generation)
    embed_backend = _env("EMBED_BACKEND", "st")        # st | openai | hash
    llm_backend = _env("LLM_BACKEND", "vllm")          # vllm | extractive

    # --- chunking ----------------------------------------------------------
    chunk_max_words = int(_env("CHUNK_MAX_WORDS", 180))
    chunk_overlap_words = int(_env("CHUNK_OVERLAP_WORDS", 30))

    # --- retrieval ---------------------------------------------------------
    top_k = int(_env("TOP_K", 6))
    candidate_k = int(_env("CANDIDATE_K", 20))
    # hard cap on passages sent to the LLM (retrieved + other-version counterparts + cross-references):
    # the 4k-token context on the 4 GB GPU must also hold the system prompt and the JSON answer
    max_sources = int(_env("MAX_SOURCES", 8))
    max_versions_compared = int(_env("MAX_VERSIONS_COMPARED", 3))
    # Cosine similarity below which a passage is treated as irrelevant.
    # Calibrated for Qwen3-Embedding-0.6B with the query instruction (see eval report).
    min_relevance = float(_env("MIN_RELEVANCE", 0.50))
    # Passages kept for the LLM must be within this distance of the best score.
    relative_cutoff = float(_env("RELATIVE_CUTOFF", 0.15))
    # Two chunks of different versions are considered "changed" below this similarity.
    version_change_threshold = float(_env("VERSION_CHANGE_THRESHOLD", 0.97))

    # --- grounding verification ------------------------------------------
    min_claim_support = float(_env("MIN_CLAIM_SUPPORT", 0.30))


settings = Settings()
for _d in (settings.data_dir, settings.uploads_dir):
    _d.mkdir(parents=True, exist_ok=True)
