"""Service-to-service authentication: the vLLM middleware and the headers the API sends to backend services.
The user-facing API itself has no authentication (checked here too)."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="policyqa-test-"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.responses import JSONResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from vllm_service_auth import ServiceAuthMiddleware  # noqa: E402

KEY = "test-service-key"


def _fake_vllm():
    ok = lambda request: JSONResponse({"ok": True})  # noqa: E731
    app = Starlette(routes=[Route(p, ok, methods=["GET", "POST"]) for p in
                            ("/health", "/v1/models", "/v1/chat/completions", "/tokenize", "/metrics")])
    app.add_middleware(ServiceAuthMiddleware, key=KEY)
    return TestClient(app)


def test_middleware_guards_every_route_except_health():
    c = _fake_vllm()
    assert c.get("/health").status_code == 200  # liveness probe stays open
    for path in ("/v1/models", "/tokenize", "/metrics"):  # vLLM's own check would leave /tokenize, /metrics open
        assert c.get(path).status_code == 401
        assert c.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.get(path, headers={"Authorization": f"Basic {KEY}"}).status_code == 401
        assert c.get(path, headers={"Authorization": f"Bearer {KEY}"}).status_code == 200
    assert c.post("/v1/chat/completions", json={}, headers={"Authorization": f"bearer {KEY}"}).status_code == 200


def test_middleware_refuses_to_start_without_a_key(monkeypatch):
    monkeypatch.delenv("SERVICE_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        ServiceAuthMiddleware(app=None)


def test_backend_clients_send_the_service_key(monkeypatch):
    from app import config, embeddings, llm

    monkeypatch.setattr(config.settings, "llm_api_key", KEY)
    monkeypatch.setattr(config.settings, "embed_api_key", KEY)
    assert llm._VLLM()._client.headers["Authorization"] == f"Bearer {KEY}"
    assert embeddings._OpenAIEmbedder()._client.headers["Authorization"] == f"Bearer {KEY}"
    assert config.auth_headers("") == {}  # no key configured -> no header (offline tests)


def test_user_side_needs_no_credentials():
    from fastapi.testclient import TestClient as AppClient

    os.environ.update(EMBED_BACKEND="hash", LLM_BACKEND="extractive")
    from app.main import app

    with AppClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/documents").status_code == 200
        assert c.get("/").status_code == 200
