"""Disposable synthetic HTTP provider shared by protocol and browser checks."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest


class FixtureHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, "Authorization" in self.headers, data))
        if getattr(self.server, "stall", False):
            if self.server.stall == "body":
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b"{")
                self.wfile.flush()
            self.server.started.set()
            self.connection.settimeout(4)
            try:
                if self.connection.recv(1) == b"":
                    self.server.closed.set()
            except ConnectionResetError:
                self.server.closed.set()
            except TimeoutError:
                pass
            return
        self.send_response(self.server.status)
        headers = getattr(self.server, "reply_headers", ())
        if callable(headers):
            headers = headers(len(self.server.calls))
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        if hasattr(self.server, "raw_reply"):
            self.wfile.write(self.server.raw_reply)
            return
        message = {"content": self.server.replies.pop(0), "reasoning_content": "discard-me"}
        self.wfile.write(json.dumps({"choices": [{"message": message}]}).encode())


@pytest.fixture
def endpoint():
    with HTTPServer(("127.0.0.1", 0), FixtureHandler) as server:
        server.calls = []
        server.status = 200
        server.replies = []
        server.origin = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
