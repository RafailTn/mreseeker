#!/usr/bin/env python3
"""Desktop launcher for the MRESeeker 3'UTR scan.

What this is, and what it deliberately is not
---------------------------------------------
It is not a second implementation of the scanner. The browser app in ``docs/`` already
runs the model, and its scores are checked against ``src/cnn/predict_cnn.py`` by the
page's own self-test. Reimplementing any of it in a desktop GUI would create a second
code path to keep correct, with no way to tell from the screen which one had drifted.

So the executable is the *same page*: this launcher serves the bundled ``docs/`` tree over
HTTP on the loopback interface and opens it in whatever browser the user already has. The
model still runs in that browser through onnxruntime-web; nothing is scored here.

Why a server at all, rather than opening the file
-------------------------------------------------
Opening ``index.html`` from disk does not work, and the failure is opaque: browsers refuse
to start a Web Worker from a ``file://`` URL and block ``fetch`` of sibling files as
cross-origin. A loopback HTTP server is the smallest thing that makes the page legal.

It binds 127.0.0.1 explicitly, never 0.0.0.0, so the server is not reachable from the
network -- someone else on the same wifi cannot read the gene database or drive the scan.
It takes an ephemeral port (0), so several copies can run without colliding.

Usage
-----
    python3 src/desktop/launcher.py            # from a checkout
    MRESeeker.exe                              # frozen, double-clicked

    --no-browser   print the URL and wait, instead of opening a browser
    --port N       pin the port instead of taking whatever is free
"""
from __future__ import annotations

import argparse
import functools
import http.server
import mimetypes
import os
import socket
import socketserver
import sys
import threading
import webbrowser
from pathlib import Path

APP_NAME = "MRESeeker 3\u2032UTR scan"


def payload_dir() -> Path:
    """The directory holding index.html, frozen or not.

    PyInstaller unpacks ``datas`` under ``sys._MEIPASS``; a plain checkout has ``docs/``
    two levels up from this file.
    """
    base = Path(getattr(sys, "_MEIPASS", "")) if getattr(sys, "frozen", False) else None
    if base:
        cand = base / "docs"
        if (cand / "index.html").is_file():
            return cand
        # Fall back to anything that looks right, so a spec change does not break the exe
        # silently; a wrong directory would otherwise serve 404s with no explanation.
        for p in base.rglob("index.html"):
            return p.parent
        raise SystemExit(f"{APP_NAME}: the bundle contains no index.html (looked under {base}).")
    here = Path(__file__).resolve().parent
    cand = here.parent.parent / "docs"
    if (cand / "index.html").is_file():
        return cand
    raise SystemExit(f"{APP_NAME}: no docs/index.html next to this checkout (looked at {cand}).")


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler without the per-request console spam."""

    def log_message(self, fmt, *args):   # noqa: A002  (signature is the base class's)
        pass

    def end_headers(self):
        # The page is served fresh each run; a cached worker or model from a previous
        # version of the app would be indistinguishable from a broken one.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def serve(directory: Path, port: int) -> tuple[socketserver.TCPServer, int]:
    # Explicit, because a frozen Python may carry a thinner mimetypes database than the
    # one this was developed against, and the page cannot start without these two:
    # a .wasm served as octet-stream fails WebAssembly streaming instantiation, and a
    # module script served as the wrong type is rejected outright.
    mimetypes.add_type("application/wasm", ".wasm")
    mimetypes.add_type("application/javascript", ".mjs")
    mimetypes.add_type("application/javascript", ".js")

    handler = functools.partial(QuietHandler, directory=str(directory))

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    try:
        httpd = Server(("127.0.0.1", port), handler)
    except OSError as e:
        raise SystemExit(f"{APP_NAME}: cannot listen on 127.0.0.1:{port} ({e}). "
                         f"Try --port 0 to take any free port.")
    return httpd, httpd.socket.getsockname()[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=APP_NAME)
    ap.add_argument("--port", type=int, default=0,
                    help="TCP port on 127.0.0.1 (default 0 = any free port).")
    ap.add_argument("--no-browser", action="store_true",
                    help="Do not open a browser; just print the URL.")
    a = ap.parse_args()

    # A frozen app's stdout is a pipe, not a tty, so Python block-buffers it and the
    # user stares at an empty console while the server is already up.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

    directory = payload_dir()
    httpd, port = serve(directory, a.port)
    url = f"http://127.0.0.1:{port}/"

    print(f"{APP_NAME}")
    print(f"  serving {directory}")
    print(f"  at      {url}")
    print()
    print("  The scan runs in your browser; nothing is sent over the network.")
    print("  Close this window, or press Ctrl-C, to stop.")
    print()

    if not a.no_browser:
        # Opened from a thread so a browser that blocks (some Linux launchers do) cannot
        # keep the server from starting to accept.
        threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
        print(f"  If no browser opened, paste {url} into one.")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped.")
    finally:
        httpd.shutdown()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
