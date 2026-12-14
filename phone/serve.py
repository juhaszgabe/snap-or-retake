#!/usr/bin/env python3
"""Serve the phone page and the ONNX model from this laptop to a phone on the same network (plan E2.C).

    python phone/serve.py --model models/phone/model.onnx [--port 8000]

Open the printed address on the phone (same Wi-Fi). The page (phone/index.html)
loads the model once, then reads each photograph on the phone itself: no
photograph is sent anywhere. Serves only this folder's files plus
/model.onnx and /model.json (the .json that scripts/export_onnx.py writes
next to the model). Nothing is published: stop it with Ctrl+C.
"""
from __future__ import annotations

import argparse
import socket
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    model: Path
    meta: Path

    def translate_path(self, path: str) -> str:
        p = path.split("?", 1)[0].split("#", 1)[0]
        if p == "/model.onnx":
            return str(self.model)
        if p == "/model.json":
            return str(self.meta)
        return super().translate_path(path)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def addresses() -> list[str]:
    """This laptop's IPv4 addresses on its networks (no packet is sent)."""
    try:
        ips = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        ips = []
    return [ip for ip in ips if not ip.startswith("127.")] or ["<this laptop's address>"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="the .onnx file from scripts/export_onnx.py")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    model = Path(a.model).resolve()
    meta = model.with_suffix(".json")
    if not model.exists() or not meta.exists():
        sys.exit(f"need {model} and {meta} (scripts/export_onnx.py writes both)")
    Handler.model, Handler.meta = model, meta
    server = ThreadingHTTPServer(("0.0.0.0", a.port), partial(Handler, directory=str(HERE)))
    print(f"model {model.name} ({model.stat().st_size / 2**20:.0f} MiB)", flush=True)
    for ip in addresses():
        print(f"on the phone, same Wi-Fi: http://{ip}:{a.port}/", flush=True)
    print("Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
