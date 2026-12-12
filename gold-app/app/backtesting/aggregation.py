"""Deterministic aggregation of CLOSED 5-minute candles into M10, M15, M30 and H1.

Rules (each one tested in tests/unit/test_timeframe_experiment.py):
- buckets sit on the UTC epoch grid, labelled by their open time (10:00 H1 = 10:00-10:55 five-minute candles);
- a bucket is kept only when ALL of its five-minute candles are present (2 for M10, 3 for M15, 6 for M30, 12 for H1).
  A bucket with a hole is dropped and counted as a missing-data event, never filled or guessed;
- the newest bucket is kept only when its last five-minute candle has closed, so a still-forming candle is never
  used by a decision;
- open = first open, high = max, low = min, close = last close, volume = sum.
A bucket that is empty because the market was closed (weekend, the daily 17:00-18:00 New York break) is simply absent
and is not a missing-data event.
The base is five minutes for gold. Research markets whose history is only affordable at a coarser step (config/
markets.yaml `base`) pass `base=` (e.g. M30): the same rules then apply to that step, and finer timeframes refuse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from app.domain.enums import Granularity
from app.market_data.quality_service import market_open

BASE = Granularity.M5
TARGETS = (Granularity.M5, Granularity.M10, Granularity.M15, Granularity.M30, Granularity.H1)
RULE = {"M5": "5min", "M10": "10min", "M15": "15min", "M30": "30min", "H1": "1h", "H4": "4h", "D": "1D"}


@dataclass
class Aggregated:
    granularity: Granularity
    candles: pd.DataFrame
    incomplete_dropped: int = 0                   # buckets with some, but not all, five-minute candles
    missing_events: list[str] = field(default_factory=list)    # open times of those buckets (first 50)
    forming_dropped: int = 0                      # the newest bucket was still forming

    def summary(self) -> dict[str, Any]:
        return {"granularity": self.granularity.value, "candles": len(self.candles),
                "incomplete_dropped": self.incomplete_dropped, "forming_dropped": self.forming_dropped,
                "missing_examples": self.missing_events[:10]}


def closed_base(m5: pd.DataFrame, now: datetime | None = None, base_g: Granularity = BASE) -> pd.DataFrame:
    """Base candles (five-minute unless told otherwise) that have closed by `now`, sorted, one per time."""
    now = now or datetime.now(UTC)
    df = m5[~m5.index.duplicated(keep="last")].sort_index()
    return df[df.index + pd.Timedelta(seconds=base_g.seconds) <= pd.Timestamp(now)]


def aggregate(m5: pd.DataFrame, target: Granularity, now: datetime | None = None,
              base_g: Granularity = BASE) -> Aggregated:
    if target.seconds % base_g.seconds or target.seconds < base_g.seconds:
        raise ValueError(f"cannot build {target.value} from {base_g.value} candles")
    step = pd.Timedelta(seconds=base_g.seconds)
    base = closed_base(m5, now, base_g)
    if target is base_g or base.empty:
        return Aggregated(target, base.copy())
    need = target.seconds // base_g.seconds
    grouped = base.resample(RULE[target.value], origin="epoch", label="left", closed="left")
    out = grouped.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    count = grouped["close"].count()
    have = count > 0
    full = count >= need
    agg = Aggregated(target, out[full].dropna(subset=["open", "high", "low", "close"]))
    partial = count[have & ~full]
    # the newest partial bucket is "still forming" when the base data simply ends inside it
    last_bucket = out.index[have][-1] if have.any() else None
    if last_bucket is not None and last_bucket in partial.index:
        bucket_end = last_bucket + pd.Timedelta(seconds=target.seconds)
        if base.index[-1] + step < bucket_end:
            partial = partial.drop(last_bucket)
            agg.forming_dropped = 1
    # the oldest bucket is cut by where the stored history starts, not by missing data
    first_bucket = out.index[have][0] if have.any() else None
    if first_bucket is not None and first_bucket in partial.index and base.index[0] > first_bucket:
        partial = partial.drop(first_bucket)
    # a partial bucket only counts as missing data if the market was open for the whole of it
    for t in partial.index:
        end = t + pd.Timedelta(seconds=target.seconds)
        if all(market_open((t + step * k + pd.Timedelta(minutes=2)).to_pydatetime())
               for k in range(int((end - t) / step))):
            agg.incomplete_dropped += 1
            if len(agg.missing_events) < 50:
                agg.missing_events.append(str(t))
    return agg


def base_missing_events(m5: pd.DataFrame, base_g: Granularity = BASE) -> list[str]:
    """Base candles missing while the market was open (between the first and last stored candle)."""
    if len(m5) < 2:
        return []
    idx = pd.DatetimeIndex(m5.index)
    full = pd.date_range(idx[0], idx[-1], freq=RULE[base_g.value])
    missing = full.difference(idx)
    return [str(t) for t in missing if market_open((t + pd.Timedelta(minutes=2)).to_pydatetime())]


def build_all(m5: pd.DataFrame, now: datetime | None = None,
              targets: tuple[Granularity, ...] = TARGETS) -> dict[Granularity, Aggregated]:
    return {g: aggregate(m5, g, now) for g in targets}
