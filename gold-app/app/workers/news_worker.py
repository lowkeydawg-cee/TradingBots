"""News worker: refreshes this week's high-impact US events from a free calendar feed (every 6 hours), reloads the
blackout windows (config/news_blackouts.yaml + data/raw/calendar.csv) and logs the next ones. No API key needed."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

from app.container import Container
from app.logging_config import get_logger
from app.market_data import calendar_feed
from app.risk.news_blackout import NewsBlackout
from app.settings import ROOT

log = get_logger("news_worker")


CALENDAR = ROOT / "data" / "raw" / "calendar.csv"
FEED_EVERY = 6 * 3600          # seconds between calendar downloads


def run_once(c: Container, now: datetime | None = None, hours: float = 48, fetch: bool = True) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    feed = None
    if fetch and (not CALENDAR.is_file() or time.time() - CALENDAR.stat().st_mtime > FEED_EVERY):
        feed = calendar_feed.refresh(CALENDAR)
    fresh = NewsBlackout.from_files(c.settings.news_blackouts_config, CALENDAR)
    c.blackout.recurring, c.blackout.events = fresh.recurring, fresh.events      # shared by agents and risk engine
    active = c.blackout.active(now)
    upcoming = [{"name": w.name, "start": w.start.isoformat(), "end": w.end.isoformat()}
                for w in c.blackout.upcoming(now, hours)]
    log.info("news_windows", active=active.name if active else None, upcoming=len(upcoming))
    return {"active": active.name if active else None, "upcoming": upcoming, "calendar_events": feed}
