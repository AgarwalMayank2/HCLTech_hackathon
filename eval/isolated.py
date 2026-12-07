"""Run a throwaway API instance (own port + own temporary data folder) loaded with the evaluation corpus.

The user's deployed instance and its documents are never touched: the eval instance has its own embedded Qdrant,
registry and audit log, and shares only the vLLM server."""
from __future__ import annotations

import os
import shutil
import signal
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


@contextmanager
def isolated_api(port: int = 8100, corpus: Path = CORPUS, env_extra: dict | None = None):
    data_dir = Path(tempfile.mkdtemp(prefix="policyqa-eval-"))
    env = {**os.environ, "DATA_DIR": str(data_dir), **(env_extra or {})}
    log = open(data_dir / "api.log", "w")
    proc = subprocess.Popen([str(ROOT / ".venv/bin/uvicorn"), "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"eval API exited during startup; see {data_dir / 'api.log'}")
            try:
                if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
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
