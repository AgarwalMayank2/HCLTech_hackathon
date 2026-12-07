"""Run a throwaway API instance (own port + own temporary data folder) loaded with the evaluation corpus.

The user's deployed instance and its documents are never touched: the eval instance has its own embedded Qdrant,
registry and audit log, and shares only the vLLM server."""
from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
CORPUS = Path(__file__).resolve().parent / "corpus"
sys.path.insert(0, str(ROOT / "scripts"))
from ingest_dir import ingest_dir  # noqa: E402


def _free_port(preferred: int) -> int:
    """The preferred port if nothing listens on it, otherwise any free port chosen by the OS."""
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", candidate))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free TCP port")


@contextmanager
def isolated_api(port: int = 8100, corpus: Path = CORPUS, env_extra: dict | None = None):
    data_dir = Path(tempfile.mkdtemp(prefix="policyqa-eval-"))
    # own data folder AND embedded Qdrant, even if QDRANT_URL / QDRANT_COLLECTION are exported in the shell
    env = {**os.environ, "DATA_DIR": str(data_dir), "QDRANT_URL": "", "QDRANT_COLLECTION": "policy_chunks",
           **(env_extra or {})}
    chosen = _free_port(port)
    if chosen != port:
        print(f">> port {port} is in use by another program; the eval instance uses port {chosen}", flush=True)
    port = chosen
    log = open(data_dir / "api.log", "w")
    proc = subprocess.Popen([str(ROOT / ".venv/bin/uvicorn"), "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"eval API exited during startup; see {data_dir / 'api.log'}")
            try:
                r = httpx.get(f"{url}/health", timeout=2)
                # only accept OUR instance: its embedded vector store lives in this run's temporary data folder
                if r.status_code == 200 and str(data_dir) in str(r.json().get("vector_store", "")):
                    break
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError("eval API not ready after 300 s")
        print(f">> eval instance on {url} (data: {data_dir}); indexing {corpus} …", flush=True)
        if ingest_dir(corpus, url, quiet=True):
            raise RuntimeError("eval corpus ingestion failed")
        yield url
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()
        shutil.rmtree(data_dir, ignore_errors=True)
