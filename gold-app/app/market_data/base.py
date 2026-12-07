"""Market data providers. All return CLOSED candles only, indexed by candle open time (UTC), and a quote.

Swap providers through MARKET_DATA_SOURCE: yahoo (free, works from Rwanda; gold futures GC=F, no bid/ask so the
spread is the configured assumption), oanda (practice server only; needs a demo token) or csv (offline files).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.domain.enums import Granularity
from app.domain.errors import DataQualityError
from app.domain.schemas import Quote

OHLCV = ["open", "high", "low", "close", "volume"]


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (429, 500, 502, 503, 504)


# Controlled retries: three tries, 1s then 2s apart, only for network errors and busy servers.
http_retry = retry(retry=retry_if_exception(_retryable), stop=stop_after_attempt(3),
                   wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)


def on_grid(df: pd.DataFrame, seconds: int) -> pd.DataFrame:
    """Drops rows whose time is not on the candle grid. Yahoo adds a still-forming row stamped with the latest quote
    time (e.g. 04:34:07 for a 1-hour or 5-minute series). It is not a candle, so it never counts as closed. Daily
    candles are left alone."""
    if df.empty or seconds >= 86_400:
        return df
    epoch = pd.Timestamp(0, tz="UTC")
    secs = ((pd.DatetimeIndex(df.index).tz_convert("UTC") - epoch) // pd.Timedelta(seconds=1)) % seconds
    return df[(secs == 0)]


def closed_only(df: pd.DataFrame, granularity: Granularity, now: datetime | None = None) -> pd.DataFrame:
    """Drops the candle that is still forming: a candle is closed once open time + its length has passed."""
    now = now or datetime.now(UTC)
    if df.empty:
        return df
    closes = df.index + pd.Timedelta(seconds=granularity.seconds)
    return df[closes <= pd.Timestamp(now)]


class MarketDataProvider(ABC):
    name: str = "base"
    has_bid_ask: bool = False          # True only when quotes carry a real bid and ask (not one price + assumed spread)

    @abstractmethod
    def candles(self, granularity: Granularity, count: int) -> pd.DataFrame:
        """The last `count` closed candles."""

    @abstractmethod
    def quote(self) -> tuple[Quote, bool]:
        """(latest price, is_assumed). is_assumed is True when bid/ask are built from one price and the
        configured spread, because the source has no real quote."""

    def close(self) -> None:  # noqa: B027  (optional hook)
        """Releases network clients."""


class CsvProvider(MarketDataProvider):
    """Offline candles from a CSV (time,open,high,low,close[,volume]). For tests, seeds and research."""

    name = "csv"

    def __init__(self, path: str | Path, assumed_spread: float, granularity: Granularity = Granularity.H4) -> None:
        self.path, self.assumed_spread, self.native = Path(path), assumed_spread, granularity
        df = pd.read_csv(self.path)
        if "time" not in df.columns:
            raise DataQualityError(f"{self.path} needs a 'time' column")
        df.index = pd.to_datetime(df.pop("time"), utc=True)
        if "volume" not in df.columns:
            df["volume"] = 0.0
        self.df = df[OHLCV].astype(float).sort_index()

    def candles(self, granularity: Granularity, count: int) -> pd.DataFrame:
        df = self.df if granularity is self.native else resample(self.df, granularity)
        return df.tail(count)

    def quote(self) -> tuple[Quote, bool]:
        last = self.df.iloc[-1]
        t = (self.df.index[-1] + pd.Timedelta(seconds=self.native.seconds)).to_pydatetime()
        half = self.assumed_spread / 2
        return Quote(time=t, bid=float(last["close"]) - half, ask=float(last["close"]) + half), True


def resample(df: pd.DataFrame, granularity: Granularity) -> pd.DataFrame:
    """Builds longer candles from shorter ones. Daily candles start at 00:00 UTC; 4-hour ones on the epoch grid."""
    rule = {"M5": "5min", "M10": "10min", "M15": "15min", "M30": "30min", "H1": "1h", "H4": "4h",
            "D": "1D"}[granularity.value]
    out = df.resample(rule, origin="epoch", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return out.dropna(subset=["open", "high", "low", "close"])
