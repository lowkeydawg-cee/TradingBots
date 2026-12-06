"""Data quality checks before any analysis: a bad candle set produces NO_TRADE, never a guess."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from app.domain.enums import Granularity

WEEKEND_GAP_HOURS = 72          # gold closes Friday evening and reopens Sunday evening (New York time)


@dataclass
class QualityReport:
    ok: bool
    problems: list[str] = field(default_factory=list)
    candles: int = 0
    last_close: datetime | None = None
    gaps: int = 0


def check(df: pd.DataFrame, granularity: Granularity, now: datetime | None = None, min_candles: int = 60,
          max_age_bars: float | None = None) -> QualityReport:
    now = now or datetime.now(UTC)
    problems: list[str] = []
    if df is None or df.empty:
        return QualityReport(False, ["no candles"])
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        problems.append("index must be UTC timestamps")
    if len(df) < min_candles:
        problems.append(f"only {len(df)} candles (need {min_candles})")
    if df.index.has_duplicates:
        problems.append(f"{int(df.index.duplicated().sum())} duplicate candle times")
    if not df.index.is_monotonic_increasing:
        problems.append("candles are out of order")
    values = df[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        problems.append("missing or infinite prices")
    elif (values <= 0).any():
        problems.append("zero or negative prices")
    else:
        bad = (df["high"] < df[["open", "close"]].max(axis=1)) | (df["low"] > df[["open", "close"]].min(axis=1))
        if bad.any():
            problems.append(f"{int(bad.sum())} candles whose high/low do not contain open/close")
        jumps = df["close"].pct_change().abs()
        if (jumps > 0.15).any():
            problems.append(f"{int((jumps > 0.15).sum())} moves over 15% in one candle (bad data?)")
    step = pd.Timedelta(seconds=granularity.seconds)
    gaps = df.index.to_series().diff()
    long_gaps = int((gaps > pd.Timedelta(hours=WEEKEND_GAP_HOURS)).sum()) if granularity is not Granularity.D else \
        int((gaps > pd.Timedelta(days=5)).sum())
    if long_gaps:
        problems.append(f"{long_gaps} gaps longer than a weekend")
    last_close = (df.index[-1] + step).to_pydatetime()
    if max_age_bars is not None:
        age = (now - last_close).total_seconds() / granularity.seconds
        if age > max_age_bars:
            problems.append(f"newest candle closed {age:.1f} bars ago (stale)")
    if last_close > now + pd.Timedelta(seconds=5):
        problems.append("newest candle has not closed yet")
    return QualityReport(not problems, problems, len(df), last_close, long_gaps)
