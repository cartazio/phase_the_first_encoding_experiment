"""Serve a low-latency local dashboard over experiment JSONL journals."""

from __future__ import annotations

import argparse
import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import ClassVar
from urllib.parse import parse_qs, urlparse

from .index import RunStore

STATIC_TYPES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


class DashboardRequestHandler(BaseHTTPRequestHandler):
    server_version = "PhaseDashboard/0.1"
    store: ClassVar[RunStore]

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/runs":
            self._send_json(self.store.summaries())
            return
        if parsed.path == "/api/series":
            query = parse_qs(parsed.query)
            run_ids = query.get("run", [])
            metric_pattern = query.get("metric", [None])[0]
            try:
                payload = self.store.series(run_ids, metric_pattern)
            except re.error as error:
                self._send_json(
                    {"error": f"invalid metric regular expression: {error}"},
                    HTTPStatus.BAD_REQUEST,
                )
                return
            self._send_json(payload)
            return
        static = STATIC_TYPES.get(parsed.path)
        if static is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        filename, content_type = static
        resource = files("phase_the_first.experiment_dashboard").joinpath(
            "static", filename
        )
        body = resource.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(
        self, payload: dict[str, object], status: HTTPStatus = HTTPStatus.OK
    ) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        del format, args


def serve(log_directory: Path, host: str, port: int) -> None:
    store = RunStore(log_directory)
    store.refresh()
    DashboardRequestHandler.store = store
    server = ThreadingHTTPServer((host, port), DashboardRequestHandler)
    print(f"phase dashboard: http://localhost:{port}/", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6010)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    serve(args.logs, args.host, args.port)


if __name__ == "__main__":
    main()
