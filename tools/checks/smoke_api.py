"""Starts the API exactly as Vercel does (deploy/vercel/app.py) and checks that it behaves when things go wrong.

    uv run --project deploy/vercel --frozen --with uvicorn python tools/checks/smoke_api.py

No key, no model and no database: every address points to a closed port on this machine. So it costs nothing, and the
question to /rag has to fail. What is checked is how it fails: quickly, with a clean message and no internal details.
"""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
CLOSED = "127.0.0.1:9"  # nothing listens there
FAKE_KEY = "smoke-test-not-a-key"
SETTINGS = {
    "ENV_FILE": "none",
    "LLM_INFERENCE_BACKEND": "openai_compatible",
    "OPENAI_API_KEY": FAKE_KEY,
    "OPENAI_BASE_URL": f"http://{CLOSED}/v1",
    "DATABASE_HOST": f"mongodb://{CLOSED}",
    "DATABASE_TIMEOUT": "1",
    "QDRANT_TIMEOUT": "1",
    "USE_QDRANT_CLOUD": "false",
    "QDRANT_DATABASE_HOST": "127.0.0.1",
    "QDRANT_DATABASE_PORT": "9",
    "TWIN_API_KEY": "",
    "OPIK_URL_OVERRIDE": f"http://{CLOSED}/",  # no traces and no error reports leave this machine
    "OPIK_SENTRY_ENABLE": "false",
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))

        return s.getsockname()[1]


def wait_until_up(client: httpx.Client, server: subprocess.Popen, seconds: int = 60) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit("The API stopped while starting. The reason is in the log above.")
        try:
            client.get("/")
        except httpx.TransportError:
            time.sleep(0.3)
        else:
            return
    raise SystemExit(f"The API did not start in {seconds} seconds.")


def run_checks(client: httpx.Client) -> list[tuple[str, bool]]:
    question = client.post("/rag", json={"query": "What is RAG?"})
    leaked = [word for word in (FAKE_KEY, "127.0.0.1", "Traceback", "mongodb") if word in question.text]
    checks = [
        ("the chat page opens", client.get("/").status_code == 200),
        ("a request without a question is refused (422)", client.post("/rag", json={}).status_code == 422),
        (
            "/reply is closed when the server has no key (503)",
            client.post("/reply", json={"message": "hi"}).status_code == 503,
        ),
        (
            "a broken service gives a clean error (5xx, JSON)",
            question.status_code >= 500 and "detail" in question.json(),
        ),
        ("the error shows no internal details", not leaked),
        ("the app still works after that error", client.get("/").status_code == 200),
    ]

    return checks


def main() -> int:
    port = free_port()
    command = [sys.executable, "-m", "uvicorn", "app:app", "--app-dir", "deploy/vercel", "--port", str(port)]
    env = {**os.environ, **SETTINGS, "PYTHONPATH": str(ROOT)}
    server = subprocess.Popen(command, cwd=ROOT, env=env)
    try:
        # 30 seconds: a visitor should not wait longer for an error.
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30, trust_env=False) as client:
            wait_until_up(client, server)
            checks = run_checks(client)
    finally:
        server.terminate()
        server.wait(timeout=20)

    for name, passed in checks:
        print(f"{'ok  ' if passed else 'FAIL'} {name}")

    return 0 if all(passed for _, passed in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
