"""Zero-dependency local frontend server with a same-origin FastAPI proxy.

Run the API in another terminal, then:
    python frontend/dev_server.py --api-url http://127.0.0.1:8000 --port 5173
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

FRONTEND_DIR = Path(__file__).resolve().parent

class FrontendHandler(SimpleHTTPRequestHandler):
  api_url = "http://127.0.0.1:8000"

  def __init__(self, *args, **kwargs):
    super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

  def _proxy(self) -> None:
    parsed = urlsplit(self.path)
    suffix = parsed.path.removeprefix("/api") or "/"
    target = f"{self.api_url.rstrip('/')}{suffix}"
    if parsed.query:
      target += f"?{parsed.query}"
    body = None
    if self.command in {"POST", "PUT", "PATCH"}:
      length = int(self.headers.get("Content-Length", "0"))
      body = self.rfile.read(length) if length else None
    headers = {}
    for name in ("Content-Type", "Accept", "X-Request-ID"):
      value = self.headers.get(name)
      if value:
          headers[name] = value
    request = Request(target, data=body, headers=headers, method=self.command)
    try:
      with urlopen(request, timeout=150) as upstream:
        payload = upstream.read()
        status = upstream.status
        content_type = upstream.headers.get("Content-Type", "application/json")
        request_id = upstream.headers.get("X-Request-ID")
    except HTTPError as exc:
      payload = exc.read()
      status = exc.code
      content_type = exc.headers.get("Content-Type", "application/json")
      request_id = exc.headers.get("X-Request-ID")
    except URLError as exc:
      payload = json.dumps({"detail": f"Backend unavailable: {exc.reason}"}).encode()
      status = 502
      content_type = "application/json"
      request_id = None
    self.send_response(status)
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(payload)))
    if request_id:
      self.send_header("X-Request-ID", request_id)
    self.end_headers()
    self.wfile.write(payload)

  def do_GET(self):
    if self.path == "/api" or self.path.startswith("/api/") or self.path.startswith("/openapi.json"):
      return self._proxy()
    return super().do_GET()

  def do_POST(self):
    if self.path.startswith("/api/"):
      return self._proxy()
    self.send_error(405, "Method not allowed")

  def log_message(self, fmt, *args):
    print(f"[frontend] {self.address_string()} - {fmt % args}")

def main() -> None:
  parser = argparse.ArgumentParser(description="Serve PersonalizeRecommender frontend and proxy /api to FastAPI")
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=5173)
  parser.add_argument("--api-url", default="http://127.0.0.1:8000")
  args = parser.parse_args()
  FrontendHandler.api_url = args.api_url
  server = ThreadingHTTPServer((args.host, args.port), FrontendHandler)
  print(f"Frontend: http://{args.host}:{args.port}")
  print(f"API proxy: /api/* -> {args.api_url}")
  try:
      server.serve_forever()
  except KeyboardInterrupt:
      print("\nStopping frontend server")
  finally:
      server.server_close()


if __name__ == "__main__":
  main()