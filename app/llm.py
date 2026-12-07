"""Generation: Qwen3-4B served by vLLM with JSON-schema guided decoding, or an extractive offline stand-in."""
from __future__ import annotations

import json
import re

import httpx

from . import prompts
from .config import auth_headers, settings
from .embeddings import tokens

_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


class LLMError(RuntimeError):
    pass


class _VLLM:
    """Qwen3-4B (AWQ) behind vLLM's OpenAI-compatible server, with JSON-schema guided decoding."""

    def __init__(self):
        # service-to-service auth: every call to vLLM carries the shared key as a Bearer token
        self._client = httpx.Client(base_url=settings.llm_url, timeout=settings.llm_timeout_s,
                                    headers=auth_headers(settings.llm_api_key))
        self._max_model_len: int | None = None

    @property
    def name(self) -> str:
        return f"vllm:{settings.llm_model}"

    def _context_len(self) -> int:
        if self._max_model_len is None:
            r = self._client.get("/v1/models")
            if r.status_code == 401:
                raise LLMError("vLLM rejected the service credentials (401): the API and the LLM server must share "
                               "the same SERVICE_API_KEY (.secrets/service_api_key)")
            models = r.json().get("data", [])
            m = next((m for m in models if m.get("id") == settings.llm_model), {})
            self._max_model_len = int(m.get("max_model_len") or 4096)
        return self._max_model_len

    def _output_budget(self, messages: list[dict]) -> int:
        """max_tokens = what is left of the context window after the prompt (vLLM rejects prompt + max_tokens > len)."""
        try:
            r = self._client.post("/tokenize", json={"model": settings.llm_model, "messages": messages,
                                                     "chat_template_kwargs": {"enable_thinking": False}})
            prompt_tokens = r.json()["count"]
        except Exception:  # noqa: BLE001 - fall back to a character estimate
            prompt_tokens = sum(len(m["content"]) for m in messages) // 3
        budget = min(settings.llm_max_tokens, self._context_len() - prompt_tokens - 16)
        if budget < 192:
            raise LLMError(f"prompt too long for the {self._context_len()}-token context ({prompt_tokens} tokens)")
        return budget

    def _chat_json(self, system: str, user: str, schema: dict, schema_name: str) -> dict:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            max_tokens = self._output_budget(messages)
        except httpx.HTTPError as e:
            raise LLMError(f"vLLM server not reachable at {settings.llm_url}: {e}") from e
        body = {
            "model": settings.llm_model,
            "messages": messages,
            "temperature": 0,
            "seed": settings.llm_seed,
            "max_tokens": max_tokens,
            # guided decoding: the output is guaranteed to parse against the schema
            "response_format": {"type": "json_schema", "json_schema": {"name": schema_name, "schema": schema}},
            # Qwen3 is a hybrid reasoning model: skip the <think> phase (latency, clean JSON)
            "chat_template_kwargs": {"enable_thinking": False},
        }
        last_err = None
        for _ in range(2):
            try:
                r = self._client.post("/v1/chat/completions", json=body)
            except httpx.HTTPError as e:
                raise LLMError(f"vLLM server not reachable at {settings.llm_url}: {e}") from e
            if r.status_code == 401:
                raise LLMError("vLLM rejected the service credentials (401): check SERVICE_API_KEY")
            if r.status_code >= 400:
                raise LLMError(f"vLLM error {r.status_code}: {r.text[:300]}")
            content = r.json()["choices"][0]["message"].get("content") or ""
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
            try:
                return json.loads(content)
            except json.JSONDecodeError as e:
                last_err = e
        raise LLMError(f"Model did not return valid JSON (output budget {max_tokens} tokens): {last_err}")

    def answer(self, question: str, sources: list[dict], version_notes: list[str]) -> dict:
        return self._chat_json(prompts.ANSWER_SYSTEM, prompts.answer_user_prompt(question, sources, version_notes),
                               prompts.ANSWER_SCHEMA, "grounded_answer")


class _ExtractiveLLM:
    """Deterministic stand-in used when no model server is available (unit tests, CI).

    It never generates text: each claim is a verbatim sentence copied from a source. When the best-matching
    sentence differs between versions of one document, it reports each version's sentence as a comparison."""

    name = "extractive-baseline"

    def answer(self, question, sources, version_notes):
        q = set(tokens(question))
        best = []
        for s in sources:
            for sent in _SENT.split(s["text"]):
                st = set(tokens(sent))
                if not st or not q:
                    continue
                best.append((len(q & st) / len(q), s, sent.strip()))
        best.sort(key=lambda x: -x[0])
        empty = {"comparisons": [], "clarifying_question": ""}
        if not best or best[0][0] < 0.34:
            return {"status": "insufficient_evidence", "claims": [], **empty,
                    "missing_evidence": "No source sentence covers the key terms of the question."}
        top_cov = best[0][0]
        top = [(s, sent) for cov, s, sent in best if cov >= top_cov - 0.15]
        current = [(s, sent) for s, sent in top if s["version_tag"] == "CURRENT"] or top
        claims = [{"statement": current[0][1], "citations": [current[0][0]["label"]]}]
        # one sentence per document version among the top matches; a comparison if their wording differs
        per_doc: dict[str, tuple] = {}
        for s, sent in top:
            per_doc.setdefault(s["doc_id"], (s, sent))
        positions = [{"source": s["label"], "says": sent} for s, sent in per_doc.values()]
        comparisons = []
        if len(positions) >= 2 and len({p["says"] for p in positions}) >= 2:
            comparisons = [{"aspect": "what each version says", "positions": positions}]
        return {"status": "answered", "claims": claims, "comparisons": comparisons, "clarifying_question": "",
                "missing_evidence": ""}


_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = _ExtractiveLLM() if settings.llm_backend == "extractive" else _VLLM()
    return _llm
