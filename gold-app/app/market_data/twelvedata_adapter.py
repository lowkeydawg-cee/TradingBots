"""SPOT gold (XAU/USD) from Twelve Data's free plan: the main price source from Rwanda (Deriv and OANDA are blocked
there), and also usable as the second cross-check source.

Needs a free API key (TWELVEDATA_API_KEY in .env). The key travels in the Authorization header, never in the URL,
so it cannot end up in an error message, a log or the data-quality table.

What it gives:
- quote(): the latest one-minute price with its source timestamp. One price, no bid/ask: the configured spread is
  assumed (labelled as assumed everywhere).
- candles(): closed candles M5, M15, M30, H1, H4 and D (Twelve Data has no 10-minute interval).
- history(): candles between two dates, paged back 5000 at a time, paced for the free plan.

Free-plan budget: 8 requests a minute and 800 a day. A local budget guard refuses a request that would go over
either limit (a data-quality error, never a silent wait), and short caches stop repeated dashboard and worker reads
from spending requests twice.
"""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from app.domain.enums import Granularity
from app.domain.errors import DataQualityError
from app.domain.schemas import Quote
from app.market_data.base import MarketDataProvider, closed_only, http_retry
from app.settings import ROOT

BASE = "https://api.twelvedata.com"
URL = f"{BASE}/time_series"
SYMBOL = "XAU/USD"
INTERVALS = {Granularity.M5: "5min", Granularity.M15: "15min", Granularity.M30: "30min", Granularity.H1: "1h",
             Granularity.H4: "4h", Granularity.D: "1day"}
MAX_PER_CALL = 5000
LIMITATIONS = ("Twelve Data free plan: one spot price per bar (no bid/ask), so spreads are modelled. Bars are built "
               "by Twelve Data from its own aggregated forex feed, which can differ slightly from any one broker. "
               "Market data only: no account, no orders.")


def parse_json(payload: Any) -> pd.DataFrame:
    if not isinstance(payload, dict):
        raise DataQualityError("Twelve Data sent something that is not a price list")
    if payload.get("status") != "ok":
        raise DataQualityError(f"Twelve Data refused: {str(payload.get('message', ''))[:160]}")
    values = payload.get("values") or []
    if not values:
        raise DataQualityError("Twelve Data sent no candles")
    df = pd.DataFrame(values)
    if not {"datetime", "open", "high", "low", "close"} <= set(df.columns):
        raise DataQualityError(f"unexpected Twelve Data columns: {list(df.columns)}")
    df.index = pd.to_datetime(df.pop("datetime"), utc=True)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[["open", "high", "low", "close", "volume"]].astype(float).dropna(subset=["open", "high", "low", "close"])
    return df[~df.index.duplicated(keep="last")].sort_index()


SHARED_LEDGER = ROOT / "data" / "twelvedata_budget.json"


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    """Machine-wide exclusive lock held on a side file `<path>.lock`: fcntl on Linux/macOS, msvcrt on Windows."""
    with open(path.with_name(path.name + ".lock"), "a+b") as lk:
        if sys.platform == "win32":
            import msvcrt

            lk.seek(0)
            while True:
                try:
                    msvcrt.locking(lk.fileno(), msvcrt.LK_LOCK, 1)  # retries for ~10 s, then raises
                    break
                except OSError:
                    continue
            try:
                yield
            finally:
                lk.seek(0)
                msvcrt.locking(lk.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)


class Budget:
    """Counts requests in the last minute and the last day; refuses one that would break the free-plan limits.

    With `path`, the count lives in a small locked file shared by every process on the machine (the live worker, the
    API, history imports), so one key's limits are counted once. Background work (history imports) may only use the
    limits minus a reserve, so an import can never starve the live price feed."""

    def __init__(self, per_minute: int = 8, per_day: int = 800, clock: Callable[[], float] = time.time,
                 path: Path | None = None, reserve_minute: int = 3, reserve_day: int = 150) -> None:
        self.per_minute, self.per_day, self.clock, self.path = per_minute, per_day, clock, path
        self.reserve_minute, self.reserve_day = reserve_minute, reserve_day
        self.calls: deque[float] = deque()

    def _limits(self, background: bool) -> tuple[int, int]:
        if background:
            return max(1, self.per_minute - self.reserve_minute), max(1, self.per_day - self.reserve_day)
        return self.per_minute, self.per_day

    @contextmanager
    def _ledger(self) -> Iterator[deque[float]]:
        if self.path is None:
            yield self.calls
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _exclusive_lock(self.path), open(self.path, "a+") as fh:
            fh.seek(0)
            try:
                calls = deque(float(x) for x in json.loads(fh.read() or "[]"))
            except ValueError:
                calls = deque()
            yield calls
            fh.seek(0)
            fh.truncate()
            fh.write(json.dumps(list(calls)))

    def spend(self, background: bool = False) -> None:
        per_minute, per_day = self._limits(background)
        now = self.clock()
        with self._ledger() as calls:
            while calls and now - calls[0] >= 86_400:
                calls.popleft()
            last_minute = sum(1 for t in calls if now - t < 60)
            if last_minute >= per_minute:
                raise DataQualityError(f"Twelve Data free-plan limit: {per_minute} requests a minute reached")
            if len(calls) >= per_day:
                raise DataQualityError(f"Twelve Data free-plan limit: {per_day} requests a day reached")
            calls.append(now)

    def wait_seconds(self, background: bool = False) -> float:
        """How long until one more request fits in the per-minute limit (0 if it fits now)."""
        per_minute, _ = self._limits(background)
        now = self.clock()
        with self._ledger() as calls:
            recent = sorted(t for t in calls if now - t < 60)
        return 0.0 if len(recent) < per_minute else max(0.0, 60 - (now - recent[0]) + 0.5)


class TwelveDataGold(MarketDataProvider):
    name = "twelvedata"
    has_bid_ask = False

    def __init__(self, api_key: str, assumed_spread: float, symbol: str = SYMBOL,
                 client: httpx.Client | None = None, budget: Budget | None = None,
                 clock: Callable[[], float] = time.time, quote_ttl: float = 30.0, candle_ttl: float = 60.0) -> None:
        if not api_key:
            raise DataQualityError("TWELVEDATA_API_KEY is not set")
        self.assumed_spread, self.symbol = assumed_spread, symbol
        self.client = client or httpx.Client(timeout=30)
        self._headers = {"Authorization": f"apikey {api_key}"}
        # the real clock = a real process: count against the machine-wide ledger (tests pass their own clock)
        self.budget = budget or Budget(clock=clock, path=SHARED_LEDGER if clock is time.time else None)
        self.clock, self.quote_ttl, self.candle_ttl = clock, quote_ttl, candle_ttl
        self._cache: dict[Any, tuple[float, Any]] = {}

    @http_retry
    def _fetch(self, path: str, params: dict[str, Any]) -> Any:
        r = self.client.get(f"{BASE}/{path}", params={"symbol": self.symbol, "timezone": "UTC", "format": "JSON",
                                                      **params}, headers=self._headers)
        r.raise_for_status()
        return r.json()

    def _get_json(self, path: str, params: dict[str, Any], ttl: float) -> Any:
        key = (path, tuple(sorted(params.items())))
        hit = self._cache.get(key)
        if hit and (self.clock() - hit[0] < ttl or self._closed_since(hit[0])):
            return hit[1]
        self.budget.spend()
        data = self._fetch(path, params)
        self._cache[key] = (self.clock(), data)
        return data

    def _closed_since(self, fetched: float) -> bool:
        """True when the market has been shut from 10 minutes before `fetched` until now (weekend, daily break): the
        price cannot have changed, so the stored answer is reused instead of spending another request. Without this
        the worker spent the whole free allowance re-asking for the same Friday close all weekend."""
        from app.market_data.quality_service import open_hours_between
        start = datetime.fromtimestamp(fetched - 600, UTC)
        return open_hours_between(start, datetime.fromtimestamp(self.clock(), UTC), step_min=5) == 0

    def _get(self, interval: str, count: int) -> Any:
        return self._get_json("time_series", {"interval": interval, "outputsize": min(count, MAX_PER_CALL)},
                              self.candle_ttl)

    @staticmethod
    def _interval(granularity: Granularity) -> str:
        interval = INTERVALS.get(granularity)
        if interval is None:
            raise DataQualityError(f"Twelve Data supports {', '.join(g.value for g in INTERVALS)} only")
        return interval

    def candles(self, granularity: Granularity, count: int) -> pd.DataFrame:
        return closed_only(parse_json(self._get(self._interval(granularity), count + 1)), granularity).tail(count)

    def quote(self) -> tuple[Quote, bool]:
        """The latest one-minute price. Its time is the end of that minute, from Twelve Data, not the fetch time."""
        d = self._get_json("quote", {"interval": "1min"}, self.quote_ttl)
        if not isinstance(d, dict) or d.get("status") == "error" or "close" not in d:
            raise DataQualityError(f"Twelve Data quote refused: {str((d or {}).get('message', 'no price'))[:160]}")
        stamp = int(d.get("last_quote_at") or (int(d["timestamp"]) + 60))
        last = float(d["close"])
        when = datetime.fromtimestamp(stamp, UTC)
        return Quote(time=when, bid=last - self.assumed_spread / 2, ask=last + self.assumed_spread / 2), True

    def history(self, granularity: Granularity, start: datetime, end: datetime | None = None,
                pace: Callable[[float], None] = time.sleep) -> pd.DataFrame:
        """Candles from `start` to `end` (or now), newest first, 5000 per request, waiting whenever the per-minute
        limit is reached. Never caches: each page is a different request."""
        interval = self._interval(granularity)
        frames: list[pd.DataFrame] = []
        until = end
        while True:
            params: dict[str, Any] = {"interval": interval, "outputsize": MAX_PER_CALL,
                                      "start_date": start.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")}
            if until is not None:
                params["end_date"] = until.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")
            for _ in range(120):                     # other processes share the key: wait for a free slot
                wait = self.budget.wait_seconds(background=True)
                if wait:
                    pace(wait)
                try:
                    self.budget.spend(background=True)  # history = background: leaves room for live prices
                    break
                except DataQualityError as exc:
                    if "a day" in str(exc):
                        raise
                    pace(5.0)
            else:
                raise DataQualityError("Twelve Data: no free request slot for 10 minutes")
            payload = self._fetch("time_series", params)
            if isinstance(payload, dict) and payload.get("status") != "ok" and frames and "no data" in str(
                    payload.get("message", "")).lower():
                break                                # paged past the first available candle
            df = parse_json(payload)
            frames.append(df)
            first = df.index[0]
            if len(df) < MAX_PER_CALL or first <= pd.Timestamp(start):
                break
            until = (first - pd.Timedelta(seconds=1)).to_pydatetime()
        out = pd.concat(frames)
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out[out.index >= pd.Timestamp(start)]

    def close(self) -> None:
        self.client.close()
