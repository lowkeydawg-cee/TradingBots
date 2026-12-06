"""Dashboard access.

- With a password (GOLD_APP_PASSWORD, or DASHBOARD_PASSWORD from pairs-bot/.env): every page and API call needs it
  (HTTP Basic, any user name). The phone's browser asks once and remembers it.
- Without a password: only this machine (127.0.0.1 / ::1) gets in. Fail closed.
- Every POST (buttons) also needs the header `X-Requested-With: gold-app`, which only this app's own page sends, so
  another website can't press a button through your logged-in browser.
- /health stays open: it shows no secrets and lets monitors check the app is up.
"""

from __future__ import annotations

import base64
import secrets
from collections.abc import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response

OPEN_PATHS = {"/health"}
LOCAL = {"127.0.0.1", "::1", "localhost"}
BUTTON_HEADER = "x-requested-with"
BUTTON_VALUE = "gold-app"


def _password_ok(header: str | None, password: str) -> bool:
    if not header or not header.lower().startswith("basic "):
        return False
    try:
        _, _, given = base64.b64decode(header[6:]).decode("utf-8").partition(":")
    except (ValueError, UnicodeDecodeError):
        return False
    return secrets.compare_digest(given.encode(), password.encode())


class AuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: object, password: Callable[[], str]) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.password = password

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if request.url.path in OPEN_PATHS:
            return await call_next(request)
        pw = self.password()
        if pw:
            if not _password_ok(request.headers.get("authorization"), pw):
                return PlainTextResponse("Password needed.", 401,
                                         headers={"WWW-Authenticate": 'Basic realm="Gold desk", charset="UTF-8"'})
        elif (request.client.host if request.client else "") not in LOCAL:
            return PlainTextResponse("This dashboard has no password yet, so it only opens on the laptop itself. "
                                     "Set GOLD_APP_PASSWORD in gold-app/.env (or DASHBOARD_PASSWORD in "
                                     "pairs-bot/.env) and restart it.", 403)
        if request.method not in ("GET", "HEAD", "OPTIONS") and \
                request.headers.get(BUTTON_HEADER, "").lower() != BUTTON_VALUE:
            return JSONResponse({"detail": "buttons only work from the dashboard page"}, 403)
        return await call_next(request)
