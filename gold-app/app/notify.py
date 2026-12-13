"""Phone alerts through ntfy (free app, no account). Best effort: an alert that fails is logged, never raised.

The topic is a secret (anyone who knows it can read the alerts), so it is never logged.
"""

from __future__ import annotations

import httpx

from app.logging_config import get_logger
from app.settings import Settings

log = get_logger("notify")


class Notifier:
    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.topic = settings.ntfy_topic.get_secret_value()
        self.server = settings.ntfy_server.rstrip("/")
        self.client = client
        self.sent: list[tuple[str, str]] = []           # kept for tests and the dashboard's "last alert"

    @property
    def enabled(self) -> bool:
        return bool(self.topic)

    def send(self, title: str, message: str, priority: str = "default", tags: str = "", actions: str = "") -> bool:
        self.sent.append((title, message))
        self.sent = self.sent[-50:]
        if not self.enabled:
            return False
        headers = {"Title": title.encode("ascii", "replace").decode(), "Priority": priority}
        if tags:
            headers["Tags"] = tags
        if actions:                                     # ntfy buttons (app/reminders.py: Taken / Skipped)
            headers["Actions"] = actions
        try:
            client = self.client or httpx.Client(timeout=15)
            r = client.post(f"{self.server}/{self.topic}", content=message.encode(), headers=headers)
            r.raise_for_status()
            return True
        except Exception as exc:  # alerts must never stop the worker
            log.warning("alert_failed", error=type(exc).__name__)
            return False
