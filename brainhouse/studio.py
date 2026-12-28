"""Loopback studio. Offline by default. Run with python -m brainhouse.studio."""

import json
import os
import select
import sqlite3
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import urlsplit

from ._cli import CommandParser
from ._json import parse_wire_json
from .model import PilotModel, ProviderError
from .pilot import MissingCapacity
from .session import (
    EndOfRecording,
    RecordedModel,
    SourceMismatch,
    StorageCleanupError,
    StorageSetupError,
    cleanup_failed,
    session,
)

ASSETS = {
    "/": ("index.html", "text/html"),
    "/studio.css": ("studio.css", "text/css"),
    "/studio.js": ("studio.js", "text/javascript"),
}


class ModelPortConflict(ValueError):
    """Studio and its local model would use the same listener."""

    def __init__(self):
        super().__init__("Studio needs a different port from the model server. Try --port 0.")


class Studio(ThreadingHTTPServer):
    # Windows SO_REUSEADDR can allow two live servers on the same address.
    allow_reuse_address = os.name != "nt"
    allow_reuse_port = False

    def __init__(self, port=8765, interval=0.85, *, model: PilotModel | None = None):
        model_port = None
        if model is not None and model.mode == "local":
            model_port = urlsplit(model.origin).port or 80
        if port == model_port:
            raise ModelPortConflict
        super().__init__(("127.0.0.1", port), Handler)
        if self.server_port == model_port:
            # A free port selected by the OS may belong to a model not yet started.
            self.server_close()
            raise ModelPortConflict
        self.host = f"127.0.0.1:{self.server_port}"
        self.interval = interval
        self.busy = threading.Lock()
        # Verification uses independent temporary stores and never calls the
        # provider. It can start while a disconnected run is still closing.
        self.verifying = threading.Lock()
        self.model = model
        self.mode = model.mode if model else "offline"
        self.run_path = "/run" if not model else "/run/" + model.mode

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(5)
        return sock, addr

    def handle_error(self, request, client_address):
        # No request data or local paths in logs.
        pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def headers_for(self, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()

    def do_GET(self):
        if self.headers.get_all("Host") != [self.server.host]:
            return self.send_error(403)
        asset = ASSETS.get(self.path)
        if not asset:
            return self.send_error(404)
        name, mime = asset
        data = files("brainhouse").joinpath("web", name).read_bytes()
        if name == "index.html":
            data = data.replace(
                b'data-mode="offline"', f'data-mode="{self.server.mode}"'.encode()
            )
        self.headers_for(mime)
        self.wfile.write(data)

    def do_POST(self):
        lengths = self.headers.get_all("Content-Length", [])
        length = lengths[0].lstrip("0") if len(lengths) == 1 else ""
        size = (
            int(length) if length.isascii() and length.isdecimal() and len(length) <= 3 else 0
        )
        if (
            self.path not in (self.server.run_path, "/reference")
            or self.headers.get_all("Host") != [self.server.host]
            or self.headers.get_all("Origin") != ["http://" + self.server.host]
            or self.headers.get_content_type() != "application/json"
            or "Transfer-Encoding" in self.headers
            or (
                self.path == "/run/cloud"
                and self.headers.get_all("X-BrainHouse-Cloud") != ["confirmed"]
            )
        ):
            self.send_error(403)
            # Closing a socket with an unread body can reset the connection
            # on Windows. Discard only a bounded, unambiguous body after
            # sending the refusal. Never parse or act on a refused request.
            if (
                0 < size <= 128
                and "Transfer-Encoding" not in self.headers
                and "Expect" not in self.headers
            ):
                self.rfile.read(size)
            return
        try:
            if not 0 < size <= 128:
                raise ValueError
            payload = self.rfile.read(size)
            if len(payload) != size:
                raise ValueError
            body = parse_wire_json(payload)
            recording = None
            if not isinstance(body, dict):
                raise ValueError
            if self.path == "/reference":
                explicit_length = "length" in body
                length = body.pop("length", 11)
                if type(length) is not int or not 1 <= length <= 11:
                    raise ValueError
            if self.path == "/reference" and "handoff" in body:
                if body.pop("handoff") is not True or "counts" not in body:
                    raise ValueError
                handoff = True
            else:
                handoff = False
            if self.path == "/reference" and set(body) == {
                "support",
                "servers",
                "mode",
                "counts",
            }:
                counts = body.pop("counts")
                recording = RecordedModel(body.pop("mode"), counts, handoff=handoff)
                # Schema 1 has public replies at events 3 and 5 through 10.
                # Older clients omit length and stop at the first missing reply.
                if explicit_length and len(counts) != sum(
                    seq <= length for seq in (3, 5, 6, 7, 8, 9, 10)
                ):
                    raise ValueError
            if set(body) != {"support", "servers"}:
                raise ValueError
            if any(type(n) is not int or not 0 <= n <= 999 for n in body.values()):
                raise ValueError
        except ValueError:
            return self.send_error(400)
        lock = self.server.verifying if self.path == "/reference" else self.server.busy
        if not lock.acquire(blocking=False):
            return self.send_error(409)
        try:
            if self.path == "/reference":
                # Never involve the configured provider when reopening a file.
                frames = []

                def collect(event):
                    frames.append(event)
                    # A partial decision must not depend on a later successful save.
                    if len(frames) == length and event["stage"] != "saved":
                        raise EndOfRecording

                try:
                    session(**body, publish=collect, model=recording)
                except EndOfRecording:
                    pass
                self.headers_for("application/json")
                self.wfile.write(json.dumps(frames).encode())
            else:
                self.headers_for("application/x-ndjson")
                model = self.server.model
                if model is not None:
                    model = replace(model, cancelled=self.disconnected)
                session(**body, publish=self.publish, model=model)
        except (
            MissingCapacity,
            StorageCleanupError,
            SourceMismatch,
            StorageSetupError,
            sqlite3.Error,
            ProviderError,
        ) as exc:
            cleanup = isinstance(exc, StorageCleanupError) or cleanup_failed(exc)
            if self.path == "/reference":
                if cleanup:
                    self.send_response(500)
                    self.send_header("X-BrainHouse-Cleanup", "failed")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    self.send_error(500)
            elif not self.disconnected():
                error = {"stage": "error", "code": "storage"}
                if isinstance(exc, StorageCleanupError):
                    error["code"] = "cleanup"
                elif isinstance(exc, MissingCapacity):
                    error["code"] = "measurement"
                elif isinstance(exc, SourceMismatch):
                    error["code"] = "sources"
                elif isinstance(exc, ProviderError):
                    error.update(code="provider", operation=exc.stage, reason=exc.reason)
                if cleanup_failed(exc):
                    error["cleanup_failed"] = True
                self.publish(error)
        except OSError:
            return
        except Exception:
            if self.path == "/reference":
                self.send_error(500)
            else:
                self.publish({"stage": "error"})
        finally:
            lock.release()

    def disconnected(self, timeout=0):
        # The request body is fully consumed and this server closes each connection.
        try:
            return bool(select.select([self.connection], [], [], timeout)[0])
        except (ValueError, OSError):
            return True

    def publish(self, event):
        self.wfile.write(json.dumps(event).encode() + b"\n")
        self.wfile.flush()
        if event["stage"] not in ("saved", "error"):
            if self.disconnected(self.server.interval):
                raise ConnectionAbortedError


def main(argv=None):
    parser = CommandParser("brainhouse.studio", "Run the local BrainHouse studio")
    parser.add_argument("--mode", choices=("offline", "local", "cloud"), default="offline")
    parser.add_argument("--port", default="8765", help="Loopback port, 0 for a free port")
    args = parser.parse_args(argv)
    if not (
        args.port.isascii()
        and args.port.isdecimal()
        and len(args.port) <= 5
        and int(args.port) <= 65535
    ):
        parser.diagnostic("Choose a port from 0 to 65535")
    try:
        provider = PilotModel.configured(args.mode)
    except ValueError as exc:
        parser.diagnostic(str(exc))
    try:
        server = Studio(port=int(args.port), model=provider)
    except ModelPortConflict as exc:
        parser.diagnostic(str(exc))
    except OSError:
        parser.diagnostic("Cannot open the local port. Try --port 0 for a free port.")
    with server:
        print(f"BrainHouse Studio ({server.mode}) - http://{server.host}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
