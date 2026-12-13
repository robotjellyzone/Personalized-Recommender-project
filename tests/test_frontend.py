from __future__ import annotations

import importlib.util
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"


def _load_dev_server():
    spec = importlib.util.spec_from_file_location(
        "personalizerecommender_frontend_dev_server",
        FRONTEND / "dev_server.py",
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_frontend_contains_all_backend_workflows() -> None:
    app = (FRONTEND / "js" / "app.js").read_text(encoding="utf-8")
    api = (FRONTEND / "js" / "api.js").read_text(encoding="utf-8")
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    for route in ("discover", "new-user", "article-lab", "similar", "copilot", "system"):
        assert route in html or route in app
    for endpoint in (
        "/health",
        "/ready",
        "/recommendations/",
        "/recommendations/cold-start/new-user",
        "/recommendations/cold-start/new-article",
        "/recommendations/similar/",
        "/users/",
        "/events/interactions",
        "/copilot",
        "/copilot/health",
        "/metrics",
    ):
        assert endpoint in api


def test_frontend_is_static_and_uses_same_origin_api_proxy() -> None:
    assert (FRONTEND / "index.html").is_file()
    assert (FRONTEND / "styles.css").is_file()
    assert (FRONTEND / "nginx.conf").is_file()
    assert (FRONTEND / "Dockerfile").is_file()
    api_client = (FRONTEND / "js" / "api.js").read_text(encoding="utf-8")
    nginx = (FRONTEND / "nginx.conf").read_text(encoding="utf-8")
    assert '"/api"' in api_client
    assert "proxy_pass http://api:8000/;" in nginx
    assert "location = /openapi.json" in nginx


def test_local_dev_server_proxies_api_prefix_to_backend() -> None:
    dev_server = _load_dev_server()
    received: dict[str, str] = {}

    class FakeApiHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            received["path"] = self.path
            payload = json.dumps({"status": "ok"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Request-ID", "backend-test-id")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            return

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeApiHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()

    dev_server.FrontendHandler.api_url = f"http://127.0.0.1:{upstream.server_port}"
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), dev_server.FrontendHandler)
    proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    proxy_thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{proxy.server_port}/api/health?full=1", timeout=3) as response:
            assert response.status == 200
            assert response.headers.get("X-Request-ID") == "backend-test-id"
            assert json.loads(response.read()) == {"status": "ok"}
        assert received["path"] == "/health?full=1"
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()
        proxy_thread.join(timeout=2)
        upstream_thread.join(timeout=2)
