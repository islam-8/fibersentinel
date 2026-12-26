"""Small dependency-free HTTP service: upload a SOR file, get the analysis."""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

from . import __version__
from .analysis import AnalysisConfig, analyze
from .io import load_trace
from .sor import SorError

MAX_BYTES = 2 * 1024 * 1024
MAX_SAMPLES = 500_000
_slots = threading.BoundedSemaphore(2)  # concurrent analyses
log = logging.getLogger("fibersentinel")


class Handler(BaseHTTPRequestHandler):
    timeout = 30
    server_version = "FiberSentinel/" + __version__

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: object) -> None:
        self._send(code, json.dumps(obj).encode())

    def do_GET(self) -> None:
        if self.path == "/":
            page = resources.files(__package__).joinpath("static/index.html").read_bytes()
            self._send(200, page, "text/html; charset=utf-8")
        elif self.path == "/health":
            self._json(200, {"status": "ok", "version": __version__})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/api/analyze":
            return self._json(404, {"error": "not found"})
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._json(411, {"error": "Content-Length required"})
        if not 0 < size <= MAX_BYTES:
            return self._json(413, {"error": f"file must be 1..{MAX_BYTES} bytes"})
        data = self.rfile.read(size)
        if not _slots.acquire(blocking=False):
            return self._json(503, {"error": "server busy, retry shortly"})
        try:
            trace = load_trace(data)
            if trace.n > MAX_SAMPLES:
                return self._json(413, {"error": "too many samples"})
            out = analyze(trace, AnalysisConfig(max_seconds=20)).to_dict()
            step = max(1, trace.n // 2000)
            out["trace"] = {"x_m": trace.x_m[::step].round(2).tolist(), "y_db": trace.y_db[::step].round(3).tolist()}
            self._json(200, out)
        except (SorError, ValueError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception:
            log.exception("analysis failed")
            self._json(500, {"error": "internal error"})
        finally:
            _slots.release()


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    logging.basicConfig(level=logging.INFO)
    with ThreadingHTTPServer((host, port), Handler) as srv:
        print(f"FiberSentinel listening on http://{host}:{port}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
