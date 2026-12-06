"""News worker: reloads the blackout calendar (config/news_blackouts.yaml + data/raw/calendar.csv) and logs the
next windows. It reads files only: no news service or API key is needed in Version 1."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.container import Container
from app.logging_config import get_logger
from app.risk.news_blackout import NewsBlackout
from app.settings import ROOT

log = get_logger("news_worker")


def run_once(c: Container, now: datetime | None = None, hours: float = 48) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    fresh = NewsBlackout.from_files(c.settings.news_blackouts_config, ROOT / "data" / "raw" / "calendar.csv")
    c.blackout.recurring, c.blackout.events = fresh.recurring, fresh.events      # shared by agents and risk engine
    active = c.blackout.active(now)
    upcoming = [{"name": w.name, "start": w.start.isoformat(), "end": w.end.isoformat()}
                for w in c.blackout.upcoming(now, hours)]
    log.info("news_windows", active=active.name if active else None, upcoming=len(upcoming))
    return {"active": active.name if active else None, "upcoming": upcoming}
