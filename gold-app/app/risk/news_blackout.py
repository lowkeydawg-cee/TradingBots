"""News blackout windows: no new orders shortly before and after big scheduled events.

Point in time: a one-off event window can carry `known_from`, the moment the app first learned of the event. Before
that moment the window does not exist, so a back-test never avoids an event it could not have known about.
Recurring rules (first-Friday jobs report, daily rollover, weekly reopen) are known in advance by definition.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

from app.domain.errors import ConfigurationError

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


@dataclass(frozen=True)
class Window:
    name: str
    start: datetime
    end: datetime
    known_from: datetime | None = None      # None: known in advance (a rule or a hand-entered scheduled date)
    origin: str = "config"                  # config | calendar_csv | stored_calendar

    def contains(self, t: datetime) -> bool:
        return self.start <= t < self.end

    def known_at(self, t: datetime) -> bool:
        return self.known_from is None or self.known_from <= t


@dataclass(frozen=True)
class Recurring:
    name: str
    rule: str                       # first_friday | daily | weekly
    at: time
    tz: ZoneInfo
    before: timedelta
    after: timedelta
    weekday: int | None = None

    def occurs_on(self, d: date) -> bool:
        if self.rule == "daily":
            return d.weekday() < 5
        if self.rule == "weekly":
            return d.weekday() == self.weekday
        if self.rule == "first_friday":
            return d.weekday() == 4 and d.day <= 7
        raise ConfigurationError(f"unknown blackout rule {self.rule!r}")

    def windows_near(self, t: datetime) -> list[Window]:
        local = t.astimezone(self.tz).date()
        out = []
        for d in (local - timedelta(days=1), local, local + timedelta(days=1)):
            if self.occurs_on(d):
                event = datetime.combine(d, self.at, tzinfo=self.tz).astimezone(UTC)
                out.append(Window(self.name, event - self.before, event + self.after))
        return out


class NewsBlackout:
    def __init__(self, recurring: list[Recurring], events: list[Window]) -> None:
        self.recurring, self.events = recurring, events

    @classmethod
    def from_files(cls, yaml_path: Path, calendar_csv: Path | None = None,
                   extra: list[Window] | None = None) -> NewsBlackout:
        try:
            data = yaml.safe_load(Path(yaml_path).read_text()) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigurationError(f"cannot read {yaml_path}: {exc}") from exc
        rec = []
        for r in data.get("recurring") or []:
            hh, mm = (int(x) for x in str(r["time"]).split(":"))
            wd = WEEKDAYS.index(str(r["weekday"]).lower()) if r.get("weekday") else None
            rec.append(Recurring(r["name"], r["rule"], time(hh, mm), ZoneInfo(r.get("tz", "UTC")),
                                 timedelta(minutes=int(r.get("minutes_before", 30))),
                                 timedelta(minutes=int(r.get("minutes_after", 30))), wd))
        events = [cls._event(e.get("title", "event"), str(e["time"]), e.get("minutes_before", 30),
                             e.get("minutes_after", 30)) for e in data.get("events") or []]
        if calendar_csv is not None and Path(calendar_csv).is_file():
            with open(calendar_csv, newline="") as fh:
                for row in csv.DictReader(fh):
                    events.append(cls._event(row["title"], row["time_utc"], row.get("minutes_before") or 30,
                                             row.get("minutes_after") or 30, origin="calendar_csv"))
        return cls(rec, events + list(extra or []))

    @staticmethod
    def _event(title: str, when: str, before: object, after: object, origin: str = "config") -> Window:
        t = datetime.fromisoformat(when.replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=UTC)
        return Window(title, t - timedelta(minutes=int(str(before))), t + timedelta(minutes=int(str(after))),
                      origin=origin)

    def active(self, t: datetime) -> Window | None:
        """The blackout window covering time t, if any, counting only events already known at time t."""
        for r in self.recurring:
            for w in r.windows_near(t):
                if w.contains(t):
                    return w
        return next((w for w in self.events if w.contains(t) and w.known_at(t)), None)

    def version(self) -> dict[str, Any]:
        """What news data a back-test used, with a hash so a result can be traced to it."""
        rules = [{"name": r.name, "rule": r.rule, "at": r.at.isoformat(), "tz": str(r.tz), "weekday": r.weekday,
                  "before_min": r.before.total_seconds() / 60, "after_min": r.after.total_seconds() / 60}
                 for r in self.recurring]
        ev = sorted([w.name, w.start.isoformat(), w.end.isoformat(),
                     w.known_from.isoformat() if w.known_from else None, w.origin] for w in self.events)
        h = hashlib.sha256(json.dumps({"rules": rules, "events": ev}, default=str).encode()).hexdigest()[:16]
        stored = [w for w in self.events if w.known_from is not None]
        return {"hash": h, "recurring_rules": len(rules), "one_off_events": len(ev),
                "events_with_first_known_time": len(stored),
                "first_known_from": min(w.known_from for w in stored if w.known_from).isoformat() if stored else None,
                "statement": "Recurring rules apply to the whole history. A one-off event blocks trading only from "
                             "the time the app first learned of it; earlier history has no one-off event windows "
                             "(no historical calendar is stored, and none is guessed)."}

    def upcoming(self, t: datetime, hours: float = 48) -> list[Window]:
        horizon = t + timedelta(hours=hours)
        found: dict[tuple[str, datetime], Window] = {}
        step = t
        while step <= horizon:
            for r in self.recurring:
                for w in r.windows_near(step):
                    if w.end > t and w.start < horizon:
                        found[(w.name, w.start)] = w
            step += timedelta(hours=12)
        for w in self.events:
            if w.end > t and w.start < horizon and w.known_at(t):
                found[(w.name, w.start)] = w
        return sorted(found.values(), key=lambda w: w.start)
