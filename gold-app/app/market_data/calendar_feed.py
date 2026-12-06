"""This week's high-impact US economic events (CPI, jobs, Fed decisions...) from a free public calendar feed,
merged into data/raw/calendar.csv, which the news blackout reads. Best effort: if the feed is down, the recurring
windows in config/news_blackouts.yaml still apply.
"""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from app.logging_config import get_logger

FEED = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
FIELDS = ["time_utc", "title", "minutes_before", "minutes_after"]
log = get_logger("calendar_feed")


def high_impact_usd(payload: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Feed rows -> calendar rows. Fed decisions get a wider window (30 min before, 90 after)."""
    out = []
    for e in payload:
        if str(e.get("country", "")).upper() != "USD" or str(e.get("impact", "")).lower() != "high":
            continue
        try:
            t = datetime.fromisoformat(str(e["date"])).astimezone(UTC)
        except (KeyError, ValueError):
            continue
        title = str(e.get("title", "event"))[:80]
        fed = any(w in title.lower() for w in ("fomc", "federal funds", "fed chair", "powell"))
        out.append({"time_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "title": title,
                    "minutes_before": "30", "minutes_after": "90" if fed else "60"})
    return out


def merge(path: Path, rows: list[dict[str, str]], now: datetime | None = None) -> int:
    """Keeps events from the last 2 days onward, adds new ones, drops duplicates. Returns the number kept."""
    now = now or datetime.now(UTC)
    keep: dict[tuple[str, str], dict[str, str]] = {}
    if path.is_file():
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                keep[(r.get("time_utc", ""), r.get("title", ""))] = {k: r.get(k, "") for k in FIELDS}
    for r in rows:
        keep[(r["time_utc"], r["title"])] = r
    cutoff = now - timedelta(days=2)

    def recent(r: dict[str, str]) -> bool:
        try:
            return datetime.fromisoformat(r["time_utc"].replace("Z", "+00:00")) >= cutoff
        except ValueError:
            return False
    rows_out = sorted((r for r in keep.values() if recent(r)), key=lambda r: r["time_utc"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows_out)
    return len(rows_out)


def refresh(path: Path, client: httpx.Client | None = None, now: datetime | None = None) -> int | None:
    """Downloads this week's events into `path`. Returns how many events the file holds, or None on failure."""
    try:
        cl = client or httpx.Client(timeout=20, headers={"User-Agent": "Mozilla/5.0 (gold-app research)"})
        r = cl.get(FEED)
        r.raise_for_status()
        return merge(path, high_impact_usd(r.json()), now)
    except Exception as exc:  # a missing calendar must never stop the worker
        log.warning("calendar_feed_failed", error=type(exc).__name__)
        return None
