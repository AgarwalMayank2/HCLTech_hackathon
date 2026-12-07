"""Service-to-service authentication for the vLLM server (loaded with `vllm serve --middleware`).

vLLM's built-in `--api-key` check only guards paths under /v1, /v2, /inference and /cohere; /tokenize, /detokenize,
/metrics, /version, ... stay open. This pure-ASGI middleware requires `Authorization: Bearer <SERVICE_API_KEY>` on
EVERY HTTP/WebSocket path except /health (kept open for liveness probes; it reveals nothing).

Only standard library + starlette (shipped with vLLM). The key is read from the environment, never from argv.
"""
from __future__ import annotations

import hashlib
import hmac
import os

from starlette.datastructures import Headers
from starlette.responses import JSONResponse

OPEN_PATHS = frozenset({"/health"})


class ServiceAuthMiddleware:
    def __init__(self, app, key: str | None = None):
        self.app = app
        key = key if key is not None else os.environ.get("SERVICE_API_KEY", "")
        if not key:
            raise RuntimeError("SERVICE_API_KEY is not set: refusing to start the LLM server without "
                               "service authentication (see scripts/service_key.sh)")
        # compare digests so the comparison time does not depend on the key's length or content
        self._digest = hashlib.sha256(key.encode()).digest()

    def _authorized(self, headers: Headers) -> bool:
        scheme, _, token = headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            return False
        return hmac.compare_digest(hashlib.sha256(token.encode()).digest(), self._digest)

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)  # lifespan events
        path = scope["path"].removeprefix(scope.get("root_path", "")) or "/"
        if path in OPEN_PATHS or self._authorized(Headers(scope=scope)):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        response = JSONResponse({"error": "Unauthorized: service credentials required"}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
        return await response(scope, receive, send)
