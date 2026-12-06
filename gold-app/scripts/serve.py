"""Runs the dashboard on one socket that accepts IPv4 AND IPv6 (the phone may reach the laptop over either through
Tailscale). `uvicorn --host ::` alone is IPv6-only on Python's asyncio, which left http://127.0.0.1:8010 refused.

    python scripts/serve.py --port 8010
"""

from __future__ import annotations

import argparse
import socket

import _bootstrap  # noqa: F401
import uvicorn


def dual_stack_socket(port: int, host: str = "::") -> socket.socket:
    """A listening socket on every address, IPv4 included; falls back to IPv4 only where IPv6 is missing."""
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    except OSError:
        sock, host = socket.socket(socket.AF_INET, socket.SOCK_STREAM), "0.0.0.0"  # noqa: S104 (on purpose: the password guards it)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(128)
    sock.set_inheritable(True)
    return sock


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8010)
    a = ap.parse_args()
    sock = dual_stack_socket(a.port)
    server = uvicorn.Server(uvicorn.Config("app.main:app", log_level="info", proxy_headers=False))
    server.run(sockets=[sock])


if __name__ == "__main__":
    main()
