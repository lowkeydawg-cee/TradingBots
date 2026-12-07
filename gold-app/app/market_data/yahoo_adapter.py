"""Free gold prices from Yahoo Finance (gold futures GC=F). Needs no account and works from Rwanda.

Limits: futures, not spot (usually a few dollars apart); no bid/ask, so the quote uses the configured assumed
spread and is flagged as assumed; 15-minute history covers about 60 days, hourly about 2 years, daily 10+ years.
"""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pandas as pd

from app.domain.enums import Granularity
from app.domain.errors import DataQualityError
from app.domain.schemas import Quote
from app.market_data.base import OHLCV, MarketDataProvider, closed_only, http_retry, on_grid, resample

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
# granularity -> (yahoo interval, history range, resample to)
PLAN = {Granularity.M5: ("5m", "60d"), Granularity.M10: ("5m", "60d"), Granularity.M15: ("15m", "60d"),
        Granularity.M30: ("30m", "60d"),
        Granularity.H1: ("1h", "730d"), Granularity.H4: ("1h", "730d"),
        Granularity.D: ("1d", "10y")}


def parse_chart(payload: dict, granularity: Granularity, now: datetime | None = None) -> pd.DataFrame:
    try:
        res = payload["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        idx = pd.to_datetime(res["timestamp"], unit="s", utc=True)
    except (KeyError, IndexError, TypeError) as exc:
        raise DataQualityError(f"unexpected Yahoo answer: {str(payload)[:200]}") from exc
    df = pd.DataFrame({k: q.get(k) for k in OHLCV}, index=idx).astype(float).dropna(subset=["open", "high", "low",
                                                                                               "close"])
    df["volume"] = df["volume"].fillna(0.0)
    if granularity is Granularity.D:
        df.index = df.index.normalize()                       # daily candles at 00:00 UTC
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = on_grid(df, 3600 if granularity is Granularity.H4 else granularity.seconds)
    if granularity is Granularity.H4:
        df = resample(df, Granularity.H4)
    return closed_only(df, granularity, now)


class YahooGold(MarketDataProvider):
    name = "yahoo"

    def __init__(self, symbol: str, assumed_spread: float, client: httpx.Client | None = None) -> None:
        self.symbol, self.assumed_spread = symbol, assumed_spread
        self.client = client or httpx.Client(timeout=20, headers={"User-Agent": "Mozilla/5.0 (gold-app research)"})

    @http_retry
    def _get(self, interval: str, rng: str, since: int | None = None) -> dict:
        params: dict[str, str | int] = {"interval": interval}
        if since is None:
            params["range"] = rng
        else:                       # range=max silently turns daily into MONTHLY bars; explicit dates stay daily
            params.update(period1=since, period2=int(datetime.now(UTC).timestamp()))
        r = self.client.get(URL.format(symbol=self.symbol), params=params)
        r.raise_for_status()
        return r.json()

    def candles(self, granularity: Granularity, count: int) -> pd.DataFrame:
        return self._fetch(granularity).tail(count)

    def _fetch(self, granularity: Granularity) -> pd.DataFrame:
        interval, rng = PLAN[granularity]
        if granularity is Granularity.H4:          # merge at the hourly level, then build 4-hour candles
            hourly = self._with_recent(parse_chart(self._get(interval, rng), Granularity.H1), Granularity.H1,
                                       interval)
            return closed_only(resample(hourly, Granularity.H4), Granularity.H4)
        if granularity is Granularity.M10:         # Yahoo has no 10-minute bars: two complete 5-minute candles each
            from app.backtesting.aggregation import aggregate

            m5 = self._with_recent(parse_chart(self._get(interval, rng), Granularity.M5), Granularity.M5, interval)
            return aggregate(m5, Granularity.M10).candles
        return self._with_recent(parse_chart(self._get(interval, rng), granularity), granularity, interval)

    def _with_recent(self, df: pd.DataFrame, granularity: Granularity, interval: str) -> pd.DataFrame:
        """Yahoo's long intraday ranges leave the newest hours with empty prices (seen 2026-12-07: 03:00 and 04:00
        blank in the 730-day answer at 05:25), so those candles would arrive hours late. A short 5-day request has
        them; its candles replace the long answer's for the same times."""
        if granularity is Granularity.D:
            return df
        try:
            recent = parse_chart(self._get(interval, "5d"), granularity)
        except Exception:  # the long answer still stands; freshness checks catch real staleness
            return df
        both = pd.concat([df, recent])
        return both[~both.index.duplicated(keep="last")].sort_index()

    def full_history(self, granularity: Granularity) -> pd.DataFrame:
        """Everything Yahoo has: daily gold futures go back to about 2000 (hourly only about 2 years)."""
        interval, rng = PLAN[granularity]
        if granularity is Granularity.D:
            df = parse_chart(self._get(interval, rng, since=0), granularity)
            gaps = df.index.to_series().diff().dt.days.median() if len(df) > 2 else 1
            if gaps and gaps > 5:
                raise DataQualityError(f"Yahoo sent {gaps:.0f}-day bars, not daily candles")
            return df
        return self._fetch(granularity)

    def quote(self) -> tuple[Quote, bool]:
        meta = self._get("1m", "1d")["chart"]["result"][0]["meta"]
        price, t = float(meta["regularMarketPrice"]), datetime.fromtimestamp(int(meta["regularMarketTime"]), UTC)
        half = self.assumed_spread / 2
        return Quote(time=t, bid=round(price - half, 3), ask=round(price + half, 3)), True

    def close(self) -> None:
        self.client.close()
