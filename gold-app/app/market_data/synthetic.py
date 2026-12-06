"""Made-up gold candles for tests, demos and offline development. NEVER evidence that a strategy works."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.domain.enums import Granularity


def synthetic_candles(n: int = 1500, granularity: Granularity = Granularity.D, seed: int = 7,
                      start_price: float = 1900.0, end: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Random walk with slow drift changes, so trends, ranges and breakouts all appear. Index = candle open (UTC)."""
    rng = np.random.default_rng(seed)
    step = pd.Timedelta(seconds=granularity.seconds)
    last_open = pd.Timestamp(end, tz="UTC") if end is not None else pd.Timestamp("2026-01-01", tz="UTC")
    idx = pd.date_range(end=last_open, periods=n, freq=step)
    vol = 0.009 * np.sqrt(granularity.seconds / 86_400)
    drift = np.repeat(rng.normal(0, vol / 4, n // 100 + 1), 100)[:n]
    rets = drift + rng.normal(0, vol, n)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start_price], close[:-1]])
    wick = np.abs(rng.normal(0, vol / 2, n)) * close
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - np.abs(rng.normal(0, vol / 2, n)) * close
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.integers(1_000, 5_000, n).astype(float)}, index=idx)


def write_csv(df: pd.DataFrame, path: str) -> None:
    out = df.copy()
    out.insert(0, "time", out.index.strftime("%Y-%m-%dT%H:%M:%SZ"))
    out.to_csv(path, index=False)
