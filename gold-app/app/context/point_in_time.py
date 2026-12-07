"""Point-in-time news for back-tests: only what was known at the decision time.

- `value_at` rebuilds an event's actual / forecast / previous as they stood at a given moment by undoing every later
  revision; before the app first received the event, nothing is known (None).
- `stored_event_windows` turns stored high-impact calendar events into blackout windows that exist only from the
  moment the app first learned of each event (`received_at`), at their scheduled time.
- `backtest_blackout` is the one news rule every back-test uses: the recurring rules and hand-entered dates from
  config/news_blackouts.yaml, plus stored events with their first-known times. It leaves out data/raw/calendar.csv,
  which is overwritten every week and records no first-known time.

No historical calendar is stored and none is guessed (an LLM never fills in past news). Before the first stored event
the back-test therefore uses the recurring rules only, and the run registry says so.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.domain.models import NewsItemRow
from app.risk.news_blackout import NewsBlackout, Window
from app.storage.database import session_scope

FIELDS = ("actual", "forecast", "previous")


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _at(text: Any) -> datetime:
    return _utc(text if isinstance(text, datetime) else datetime.fromisoformat(str(text).replace("Z", "+00:00")))


def value_at(row: dict[str, Any], field: str, t: datetime) -> str | None:
    """The value of `field` as the app knew it at time t (None before the event was first received)."""
    if field not in FIELDS:
        raise ValueError(f"not a calendar value: {field}")
    if _at(row["received_at"]) > _utc(t):
        return None
    value = str(row.get(field) or "")
    for rev in reversed(list(row.get("revisions") or [])):
        if rev.get("field") == field and _at(rev["at"]) > _utc(t):
            value = str(rev.get("old") or "")
    return value


def first_known(row: dict[str, Any]) -> dict[str, Any]:
    """The values exactly as first received, before any release or revision."""
    at = _at(row["received_at"])
    return {"at": at.isoformat(), **{f: value_at(row, f, at) for f in FIELDS}}


def _rules(yaml_path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(Path(yaml_path).read_text()) or {}
    except (OSError, yaml.YAMLError):
        data = {}
    return dict(data.get("stored_events") or {})


def stored_event_windows(sessions: sessionmaker[Session], impacts: tuple[str, ...] = ("high",),
                         minutes_before: int = 30, minutes_after: int = 60) -> list[Window]:
    with session_scope(sessions) as s:
        rows = s.scalars(select(NewsItemRow).where(NewsItemRow.kind == "event",
                                                   NewsItemRow.published_at.is_not(None))).all()
        out = []
        for r in rows:
            if (r.impact or "").lower() not in impacts or r.published_at is None:
                continue
            when = _utc(r.published_at)
            out.append(Window(r.title, when - timedelta(minutes=minutes_before),
                              when + timedelta(minutes=minutes_after), known_from=_utc(r.received_at),
                              origin="stored_calendar"))
        return out


def backtest_blackout(sessions: sessionmaker[Session] | None, yaml_path: Path) -> NewsBlackout:
    cfg = _rules(yaml_path)
    extra: list[Window] = []
    if sessions is not None and cfg.get("enabled", True):
        extra = stored_event_windows(sessions, tuple(str(i).lower() for i in cfg.get("impacts", ["high"])),
                                     int(cfg.get("minutes_before", 30)), int(cfg.get("minutes_after", 60)))
    return NewsBlackout.from_files(yaml_path, None, extra)
