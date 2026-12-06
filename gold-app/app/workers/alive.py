"""The worker's "I'm alive" file: written after every pass, read by the dashboard and by pairs-bot/heartbeat.py
(which sends a phone alert when it goes quiet). A plain file so other programs can check it without a database."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from app.settings import ROOT

PATH = ROOT / "data" / "worker_heartbeat.txt"


def touch(path: Path = PATH, now: datetime | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((now or datetime.now(UTC)).isoformat() + "\n")


def last_seen(path: Path = PATH) -> datetime | None:
    try:
        return datetime.fromisoformat(path.read_text().strip())
    except (OSError, ValueError):
        return None
