"""Internal trade ideas: structured opinions from people and agents, scored against later prices.

An idea is a record, never an instruction: nothing in the strategy, risk or execution code reads this module, and an
idea (or public sentiment) can never trigger or approve a demo order. Ideas are resolved deterministically from
stored candles of the idea's timeframe:
- WAITING until a candle trades inside the entry zone (entry = that candle's open, kept inside the zone);
- then WIN at the target or LOSS at the stop (if one candle touches both, the stop counts: the cautious choice);
- EXPIRED_NO_ENTRY if the zone was never reached before expiry; EXPIRED_OPEN (marked at the last close) if it was
  entered but neither level was hit by expiry.
Outcome R = (exit - entry) / (entry - stop) for a BUY (mirrored for SELL).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.domain.enums import Granularity
from app.domain.models import TradeIdeaRow
from app.storage.database import session_scope

FINAL = ("WIN", "LOSS", "EXPIRED_NO_ENTRY", "EXPIRED_OPEN")


class IdeaIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    direction: Literal["BUY", "SELL"]
    timeframe: Literal["M5", "M10", "M15", "M30", "H1", "H4", "D"]
    entry_low: float = Field(gt=0)
    entry_high: float = Field(gt=0)
    stop: float = Field(gt=0)
    target: float = Field(gt=0)
    thesis: str = Field(min_length=10, max_length=2000)
    expires_at: datetime
    author: str = Field(min_length=1, max_length=48)
    author_kind: Literal["user", "agent"] = "user"
    strategy: str = Field(default="", max_length=48)

    @model_validator(mode="after")
    def _levels(self) -> IdeaIn:
        if self.entry_low > self.entry_high:
            raise ValueError("entry_low must not be above entry_high")
        if self.direction == "BUY" and not (self.stop < self.entry_low and self.target > self.entry_high):
            raise ValueError("a BUY needs the stop below the entry zone and the target above it")
        if self.direction == "SELL" and not (self.stop > self.entry_high and self.target < self.entry_low):
            raise ValueError("a SELL needs the stop above the entry zone and the target below it")
        exp = self.expires_at if self.expires_at.tzinfo else self.expires_at.replace(tzinfo=UTC)
        self.expires_at = exp.astimezone(UTC)
        return self


def add(sessions: sessionmaker[Session], idea: IdeaIn, now: datetime | None = None) -> int:
    now = now or datetime.now(UTC)
    if idea.expires_at <= now:
        raise ValueError("the expiry must be in the future")
    if idea.expires_at > now + timedelta(days=60):
        raise ValueError("the expiry can be at most 60 days ahead")
    with session_scope(sessions) as s:
        row = TradeIdeaRow(created_at=now, outcome="WAITING", **idea.model_dump())
        s.add(row)
        s.flush()
        return int(row.id)


def _utc(t: datetime | None) -> datetime | None:
    if t is None:
        return None
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


def resolve_one(row: TradeIdeaRow, df: pd.DataFrame, g: Granularity, now: datetime) -> None:
    """Updates one idea from candles of its timeframe (index = open time, UTC). Only candles that opened after the
    idea was recorded and closed by `now` count."""
    created, expires = _utc(row.created_at), _utc(row.expires_at)
    assert created is not None and expires is not None
    step = pd.Timedelta(seconds=g.seconds)
    end = min(pd.Timestamp(now), pd.Timestamp(expires))
    part = df[(df.index >= pd.Timestamp(created)) & (df.index + step <= end)]
    s = 1.0 if row.direction == "BUY" else -1.0
    entered = row.entered_at is not None
    entry = _entry_price(row, df) if entered else None
    if entered:                                # already entered on an earlier pass: look only after the entry
        part = part[part.index >= pd.Timestamp(_utc(row.entered_at))]
    for t, c in part.iterrows():
        if not entered:
            if c["low"] <= row.entry_high and c["high"] >= row.entry_low:
                entered, row.entered_at = True, t.to_pydatetime()
                entry = min(max(float(c["open"]), row.entry_low), row.entry_high)
            else:
                continue
        assert entry is not None
        hit_stop = c["low"] <= row.stop if s > 0 else c["high"] >= row.stop
        hit_target = c["high"] >= row.target if s > 0 else c["low"] <= row.target
        if hit_stop or hit_target:
            exit_ = row.stop if hit_stop else row.target
            row.outcome = "LOSS" if hit_stop else "WIN"
            row.outcome_r = round(s * (exit_ - entry) / abs(entry - row.stop), 3)
            row.resolved_at = (t + step).to_pydatetime()
            return
    if pd.Timestamp(now) >= pd.Timestamp(expires):
        if not entered:
            row.outcome, row.outcome_r = "EXPIRED_NO_ENTRY", None
        else:
            assert entry is not None
            last = float(part["close"].iloc[-1]) if len(part) else entry
            row.outcome, row.outcome_r = "EXPIRED_OPEN", round(s * (last - entry) / abs(entry - row.stop), 3)
        row.resolved_at = expires
        return
    row.outcome = "OPEN" if entered else "WAITING"


def _entry_price(row: TradeIdeaRow, df: pd.DataFrame) -> float:
    t = pd.Timestamp(_utc(row.entered_at))
    if t in df.index:
        return min(max(float(df.loc[t, "open"]), row.entry_low), row.entry_high)
    return (row.entry_low + row.entry_high) / 2


def resolve(sessions: sessionmaker[Session], load: Any, now: datetime | None = None) -> int:
    """`load(granularity) -> DataFrame` of stored candles. Returns how many ideas changed state."""
    now = now or datetime.now(UTC)
    changed = 0
    cache: dict[str, pd.DataFrame] = {}
    with session_scope(sessions) as s:
        rows = list(s.scalars(select(TradeIdeaRow).where(TradeIdeaRow.outcome.not_in(FINAL))))
        for r in rows:
            g = Granularity(r.timeframe)
            if r.timeframe not in cache:
                try:
                    cache[r.timeframe] = load(g)
                except Exception:  # no candles for that timeframe yet: try again next pass
                    cache[r.timeframe] = pd.DataFrame(columns=["open", "high", "low", "close"])
            before = (r.outcome, r.outcome_r)
            resolve_one(r, cache[r.timeframe], g, now)
            changed += int((r.outcome, r.outcome_r) != before)
    return changed


def _view(r: TradeIdeaRow) -> dict[str, Any]:
    d = {c.name: getattr(r, c.name) for c in TradeIdeaRow.__table__.columns}
    return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in d.items()}


def latest(sessions: sessionmaker[Session], n: int = 50) -> list[dict[str, Any]]:
    with session_scope(sessions) as s:
        return [_view(r) for r in s.scalars(select(TradeIdeaRow).order_by(TradeIdeaRow.id.desc()).limit(n))]


def performance(sessions: sessionmaker[Session]) -> dict[str, Any]:
    """Historical record per author and per strategy (resolved ideas with an entry only count toward R)."""
    with session_scope(sessions) as s:
        rows = list(s.scalars(select(TradeIdeaRow)))

        def table(key: str) -> list[dict[str, Any]]:
            groups: dict[str, list[TradeIdeaRow]] = {}
            for r in rows:
                name = getattr(r, key) or "(none)"
                if key == "author":
                    name = f"{name} ({r.author_kind})"
                groups.setdefault(name, []).append(r)
            out = []
            for name, rs in groups.items():
                scored = [r for r in rs if r.outcome in ("WIN", "LOSS", "EXPIRED_OPEN") and r.outcome_r is not None]
                wins = sum(1 for r in scored if (r.outcome_r or 0) > 0)
                out.append({"name": name, "ideas": len(rs), "scored": len(scored),
                            "open": sum(1 for r in rs if r.outcome in ("WAITING", "OPEN")),
                            "never_entered": sum(1 for r in rs if r.outcome == "EXPIRED_NO_ENTRY"),
                            "win_rate": round(wins / len(scored), 3) if scored else None,
                            "avg_r": round(sum(r.outcome_r or 0 for r in scored) / len(scored), 3) if scored
                            else None,
                            "total_r": round(sum(r.outcome_r or 0 for r in scored), 2)})
            return sorted(out, key=lambda x: (-(x["scored"]), x["name"]))
        return {"by_author": table("author"), "by_strategy": table("strategy"),
                "note": "Past ideas only. An idea is a record of an opinion; it never places or approves a trade."}
