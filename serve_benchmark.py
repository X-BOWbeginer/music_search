"""Serve the benchmark and its two downloads only on the local machine."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

RESULTS = Path(__file__).resolve().parent / "results"
FILES = {"benchmark.html": "text/html", "test_metrics.csv": "text/csv",
         "tables.md": "text/plain"}


class BenchmarkHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        name = urlsplit(self.path).path.removeprefix("/") or "benchmark.html"
        if name not in FILES:
            self.send_error(404)
            return
        content = (RESULTS / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", FILES[name] + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), BenchmarkHandler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
