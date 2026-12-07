# Copyright 2026 Sujal Gupta
# SPDX-License-Identifier: AGPL-3.0-only (see LICENSE)

"""Local launcher for Virtual Cryoprotectant Workspace on macOS, Windows, and Linux."""

from __future__ import annotations

import argparse
import os
import socket
import threading
import time
import webbrowser

import uvicorn

from vcw.system_preflight import PreflightMonitor

LOOPBACK_BIND_HOSTS = {"127.0.0.1", "localhost", "::1"}

SHARE_INSTRUCTIONS = """
Sharing mode is on. The server still listens only on 127.0.0.1:{port}.

To give a reviewer a temporary public link, open a second terminal and run:

    cloudflared tunnel --url http://127.0.0.1:{port}

cloudflared prints an https address ending in trycloudflare.com. Send that
address to the reviewer. This program never starts a tunnel by itself.

What changes while sharing:
  - Remote visitors open the four-stage workspace directly without a login wall.
  - Requests that arrive through the tunnel count as remote. Remote visitors
    cannot open a terminal on this computer, cannot run local ORCA processes,
    and never see host filesystem paths.

To stop sharing, press Ctrl+C in the cloudflared window.
"""


def _wait_and_open_browser(host: str, port: int, timeout_seconds: float = 8.0) -> None:
    """Wait until the server accepts connections, then open the default browser."""
    connect_host = "127.0.0.1" if host in {"0.0.0.0", "::", "localhost"} else host
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.25)
            if sock.connect_ex((connect_host, port)) == 0:
                webbrowser.open(f"http://{connect_host}:{port}")
                return
        time.sleep(0.15)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the Virtual Cryoprotectant Workspace web application.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1, this computer only).")
    parser.add_argument("--port", type=int, default=8765, help="TCP port (default: 8765).")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    parser.add_argument("--reload", action="store_true", help="Reload when Python files change (development).")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Sharing mode for a reviewer behind a tunnel. Prints tunnel instructions; never starts one.",
    )
    return parser


def format_preflight_banner(monitor: PreflightMonitor | None = None) -> str:
    """Return a concise terminal preflight summary before starting Uvicorn."""
    active_monitor = monitor if monitor is not None else PreflightMonitor()
    report = active_monitor.evaluate(localhost=True)
    if report["ready_to_work"]:
        if report["already_verified"]:
            return "System preflight: verified (all required Python packages and reference datasets present)."
        return "System preflight: initial check passed (all required Python packages and reference datasets verified)."
    return f"System preflight warning: {report['summary_message']}\n  Recovery: {report['install_mac']}"


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.share:
        if args.host not in LOOPBACK_BIND_HOSTS:
            parser.error("--share keeps the server on 127.0.0.1. Remove --host or set it to 127.0.0.1.")
        args.host = "127.0.0.1"
        os.environ["VCW_SHARE_MODE"] = "1"
        print(SHARE_INSTRUCTIONS.format(port=args.port))
    else:
        os.environ.pop("VCW_SHARE_MODE", None)

    print(format_preflight_banner())
    print(f"Virtual Cryoprotectant Workspace starting at http://{args.host}:{args.port}")

    if not args.no_browser:
        threading.Thread(target=_wait_and_open_browser, args=(args.host, args.port), daemon=True).start()

    uvicorn.run(
        "vcw.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        proxy_headers=False,
        server_header=False,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
