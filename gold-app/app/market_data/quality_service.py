"""Data-quality service: is the data good enough to decide on, and may the app place demo orders with it?

It records, per source and timeframe: the source name, its last successful update, the age of the newest candle,
missing and duplicate candles, timestamp gaps, whether bid/ask and a real spread exist, provider errors and the
current status (OK, DEGRADED, STALE, UNAVAILABLE, MARKET_CLOSED). Thresholds are in config/data_quality.yaml.

Rules:
- stale or unavailable data stops the decision with DATA_STALE / DATA_UNAVAILABLE; it is never a quiet NO_TRADE;
- sources plug in through the MarketDataProvider interface; a second source is set with SECONDARY_MARKET_DATA_SOURCE
  and the strategies never see which source a candle came from;
- with ONE source there is nothing to cross-check a wrong price against, so the app runs in
  "Single-source mode: research only. Paper execution disabled."
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml
from sqlalchemy.orm import Session, sessionmaker

from app.domain.enums import DataStatus, Granularity
from app.domain.models import DataSourceRow
from app.settings import ROOT
from app.storage.database import session_scope

CONFIG = ROOT / "config" / "data_quality.yaml"
SINGLE_SOURCE_MESSAGE = "Single-source mode: research only. Paper execution disabled."
NEW_YORK = ZoneInfo("America/New_York")
HOLD_ENABLED = True          # tests switch this off to exercise the order path; the config decides in the app


@lru_cache(maxsize=4)
def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text()))


# --- market hours -----------------------------------------------------------------------------------------------------
# gold (COMEX GC): Sunday 18:00 to Friday 17:00 New York, daily break 17:00-18:00. This app trades gold only; the other
# calendars exist for research runs on other markets (scripts/market_experiment.py), switched with `calendar(...)`:
# crypto trades 24/7; fx = Sunday 17:00 to Friday 17:00 New York with no daily break.
CALENDARS = ("gold", "fx", "crypto")
_calendar = "gold"


@contextmanager
def calendar(name: str) -> Iterator[None]:
    """Temporarily use another market's trading hours (research runs only; the app itself is always gold)."""
    global _calendar
    if name not in CALENDARS:
        raise ValueError(f"unknown market calendar {name!r}; known: {', '.join(CALENDARS)}")
    before, _calendar = _calendar, name
    try:
        yield
    finally:
        _calendar = before


def market_open(t: datetime) -> bool:
    if _calendar == "crypto":
        return True
    et = t.astimezone(NEW_YORK)
    wd, h = et.weekday(), et.hour
    if _calendar == "fx":
        return not (wd == 5 or (wd == 4 and h >= 17) or (wd == 6 and h < 17))
    if wd == 5 or (wd == 4 and h >= 17) or (wd == 6 and h < 18):
        return False
    return h != 17


def in_trading_hours(index: pd.DatetimeIndex, seconds: int) -> np.ndarray:
    """True for candles whose middle falls inside gold's trading hours (same rule as market_open, vectorised).
    Some feeds print flat candles over the weekend; those are not market prices and must not reach a strategy."""
    if len(index) == 0:
        return np.zeros(0, dtype=bool)
    if _calendar == "crypto":
        return np.ones(len(index), dtype=bool)
    mid = pd.DatetimeIndex(index).tz_convert("UTC") + pd.Timedelta(seconds=seconds / 2)
    et = mid.tz_convert(NEW_YORK)
    wd, h = np.asarray(et.weekday), np.asarray(et.hour)
    if _calendar == "fx":
        return np.asarray(~((wd == 5) | ((wd == 4) & (h >= 17)) | ((wd == 6) & (h < 17))))
    closed = (wd == 5) | ((wd == 4) & (h >= 17)) | ((wd == 6) & (h < 18)) | (h == 17)
    return np.asarray(~closed)


def open_hours_between(a: datetime, b: datetime, step_min: int = 15) -> float:
    """Hours the market was open between a and b (15-minute resolution). Spans longer than 30 days are returned as
    their plain length: far beyond any threshold either way."""
    if b <= a:
        return 0.0
    if b - a > timedelta(days=30):
        return (b - a).total_seconds() / 3600
    t, step, n = a, timedelta(minutes=step_min), 0
    while t < b:
        if market_open(t + step / 2):
            n += 1
        t += step
    return n * step_min / 60


# --- recording what each source did --------------------------------------------------------------------------------
def source_key(source: str, role: str, g: Granularity) -> str:
    return f"{source}:{role}:{g.value}"


def record_fetch(sessions: sessionmaker[Session], source: str, role: str, g: Granularity, df: pd.DataFrame | None,
                 error: str = "", has_bid_ask: bool = False, now: datetime | None = None) -> None:
    now = now or datetime.now(UTC)
    with session_scope(sessions) as s:
        key = source_key(source, role, g)
        row = s.get(DataSourceRow, key)
        if row is None:
            row = DataSourceRow(key=key, source=source, role=role, granularity=g.value, last_error="", error_count=0,
                                consecutive_errors=0, last_rows=0, last_duplicates=0)
            s.add(row)
        row.last_attempt_at, row.has_bid_ask = now, has_bid_ask
        if error:
            row.last_error = error[:300]
            row.error_count = (row.error_count or 0) + 1
            row.consecutive_errors = (row.consecutive_errors or 0) + 1
        else:
            row.last_success_at, row.consecutive_errors = now, 0
            row.last_rows = 0 if df is None else len(df)
            row.last_duplicates = 0 if df is None else int(pd.DatetimeIndex(df.index).duplicated().sum())
            if df is not None and len(df):
                row.last_candle_time = pd.Timestamp(df.index[-1]).to_pydatetime()
                row.last_close = float(df["close"].iloc[-1])


def _rows(sessions: sessionmaker[Session], g: Granularity) -> dict[str, dict[str, Any]]:
    with session_scope(sessions) as s:
        rows = s.query(DataSourceRow).filter(DataSourceRow.granularity == g.value).all()
        return {r.role: {c.name: getattr(r, c.name) for c in DataSourceRow.__table__.columns} for r in rows}


def _utc(t: datetime | None) -> datetime | None:
    if t is None:
        return None
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


# --- the verdict ---------------------------------------------------------------------------------------------------
@dataclass
class QualityStatus:
    granularity: str
    status: str
    source: str
    secondary: str | None
    single_source: bool
    paper_execution_allowed: bool
    message: str
    last_success_at: str | None = None
    newest_candle_close: str | None = None
    age_open_hours: float | None = None
    candles: int = 0
    missing_candles: int = 0
    duplicate_candles: int = 0
    gaps: list[dict[str, Any]] = field(default_factory=list)
    bid_ask_available: bool = False
    spread_available: bool = False
    provider_errors: dict[str, Any] = field(default_factory=dict)
    source_disagreement: float | None = None
    problems: list[str] = field(default_factory=list)
    thresholds: dict[str, Any] = field(default_factory=dict)
    checked_at: str = ""
    paper_entries_held: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def usable(self) -> bool:
        return self.status in (DataStatus.OK.value, DataStatus.DEGRADED.value, DataStatus.MARKET_CLOSED.value)


def evaluate(df: pd.DataFrame, g: Granularity, sessions: sessionmaker[Session] | None, primary: str,
             secondary: str | None, orders_allowed: bool, now: datetime | None = None,
             cfg: dict[str, Any] | None = None) -> QualityStatus:
    """Judges the stored candles `df` (newest last) plus what the sources recorded. Database reads only."""
    now = now or datetime.now(UTC)
    cfg = cfg or load_config()
    th = cfg["timeframes"][g.value]
    rows = _rows(sessions, g) if sessions is not None else {}
    prow, srow = rows.get("primary") or {}, rows.get("secondary") or {}
    problems: list[str] = []
    unavailable = stale = degraded = False
    step = timedelta(seconds=g.seconds)
    step_open = min(g.seconds / 3600, 23.0)

    q = QualityStatus(granularity=g.value, status="", source=primary, secondary=secondary or None,
                      single_source=True, paper_execution_allowed=False, message="", thresholds=dict(th),
                      checked_at=now.isoformat(), candles=0 if df is None else len(df),
                      bid_ask_available=bool(prow.get("has_bid_ask")), spread_available=bool(prow.get("has_bid_ask")),
                      last_success_at=str(_utc(prow.get("last_success_at"))) if prow.get("last_success_at") else None,
                      duplicate_candles=int(prow.get("last_duplicates") or 0))
    q.provider_errors = {"primary": {"consecutive": int(prow.get("consecutive_errors") or 0),
                                     "total": int(prow.get("error_count") or 0), "last": prow.get("last_error") or ""}}
    if int(prow.get("consecutive_errors") or 0) >= cfg["max_consecutive_errors"]:
        unavailable = True
        problems.append(f"{primary} failed {prow['consecutive_errors']} times in a row: {prow.get('last_error')}")

    if df is None or df.empty:
        unavailable = True
        problems.append("no candles stored")
    else:
        idx = pd.DatetimeIndex(df.index)
        if len(df) < th["history_bars"]:
            unavailable = True
            problems.append(f"insufficient history: {len(df)} candles (need {th['history_bars']})")
        dup = int(idx.duplicated().sum())
        q.duplicate_candles += dup
        last_close = (idx[-1] + step).to_pydatetime()
        q.newest_candle_close = last_close.isoformat()
        q.age_open_hours = round(open_hours_between(last_close, now), 2)
        if last_close > now + timedelta(seconds=5):
            unavailable = True
            problems.append("newest candle has not closed yet")
        elif q.age_open_hours > th["stale_after_open_hours"]:
            stale = True
            problems.append(f"newest candle closed {q.age_open_hours:g} open-market hours ago "
                            f"(limit {th['stale_after_open_hours']:g})")
        recent = idx[-(th["recent_bars"] + 1):]
        for a, b in zip(recent[:-1], recent[1:], strict=True):
            hole = open_hours_between((a + step).to_pydatetime(), b.to_pydatetime())
            missing = int(hole // (0.9 * step_open))
            if missing:
                q.missing_candles += missing
                q.gaps.append({"after": str(a + step), "before": str(b), "open_hours": round(hole, 2),
                               "missing_candles": missing})
                if hole >= th["gap_open_hours"]:
                    unavailable = True
                    problems.append(f"{hole:g}-hour gap in the data before {b:%d %b %H:%M} UTC")

    q.single_source = not secondary
    if secondary:
        q.provider_errors["secondary"] = {"consecutive": int(srow.get("consecutive_errors") or 0),
                                          "total": int(srow.get("error_count") or 0),
                                          "last": srow.get("last_error") or ""}
        s_ok = bool(srow) and int(srow.get("consecutive_errors") or 0) < cfg["max_consecutive_errors"] \
            and srow.get("last_success_at") is not None
        if not s_ok:
            degraded, q.single_source = True, True
            problems.append(f"second source {secondary} is not answering: running on one source")
        elif df is not None and len(df) and srow.get("last_candle_time") is not None:
            t = pd.Timestamp(_utc(srow["last_candle_time"]))
            if t in pd.DatetimeIndex(df.index) and srow.get("last_close"):
                p_close = float(df.loc[t, "close"])
                diff = abs(p_close - float(srow["last_close"])) / p_close
                q.source_disagreement = round(diff, 4)
                if diff > cfg["max_source_disagreement"]:
                    unavailable = True
                    problems.append(f"sources disagree by {diff:.1%} on the {t:%d %b %H:%M} candle")

    if unavailable:
        q.status = DataStatus.UNAVAILABLE.value
    elif stale:
        q.status = DataStatus.STALE.value
    elif not market_open(now):
        q.status = DataStatus.MARKET_CLOSED.value
    elif degraded:
        q.status = DataStatus.DEGRADED.value
    else:
        q.status = DataStatus.OK.value
    q.problems = problems
    hold = (cfg.get("hold_paper_entries") or {}) if HOLD_ENABLED else {}
    q.paper_entries_held = bool(hold.get("active"))
    q.paper_execution_allowed = bool(orders_allowed and not q.single_source and not q.paper_entries_held
                                     and q.status in (DataStatus.OK.value, DataStatus.MARKET_CLOSED.value))
    if q.paper_entries_held:
        q.message = str(hold.get("reason") or "Paper entries are held.")
        if q.single_source:
            q.message += " " + SINGLE_SOURCE_MESSAGE
    elif q.single_source:
        q.message = SINGLE_SOURCE_MESSAGE
    elif not q.paper_execution_allowed:
        q.message = f"Data {q.status.lower().replace('_', ' ')}: no demo orders."
    else:
        q.message = "Two sources agree: demo orders allowed when the rules and risk checks pass."
    return q
