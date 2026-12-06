"""Daily SPOT gold (XAU/USD) from Stooq's free CSV download, for longer and closer-to-spot backtests.

Research only: daily candles, no bid/ask (the configured spread is assumed), no account needed. Stooq can refuse
automated downloads at times; callers fall back to Yahoo futures and say so.
"""

from __future__ import annotations

import io

import httpx
import pandas as pd

from app.domain.enums import Granularity
from app.domain.errors import DataQualityError
from app.domain.schemas import Quote
from app.market_data.base import MarketDataProvider, closed_only, http_retry

URL = "https://stooq.com/q/d/l/"


def parse_csv(text: str) -> pd.DataFrame:
    if not text.lstrip().lower().startswith("date"):
        raise DataQualityError(f"Stooq did not send a price file: {text[:120]!r}")
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"date", "open", "high", "low", "close"} <= set(df.columns):
        raise DataQualityError(f"unexpected Stooq columns: {list(df.columns)}")
    df.index = pd.to_datetime(df.pop("date"), utc=True)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[["open", "high", "low", "close", "volume"]].astype(float).dropna(subset=["open", "high", "low", "close"])
    return df[~df.index.duplicated(keep="last")].sort_index()


class StooqSpotGold(MarketDataProvider):
    name = "stooq"

    def __init__(self, assumed_spread: float, symbol: str = "xauusd", client: httpx.Client | None = None) -> None:
        self.assumed_spread, self.symbol = assumed_spread, symbol
        self.client = client or httpx.Client(timeout=30, headers={"User-Agent": "Mozilla/5.0 (gold-app research)"})

    @http_retry
    def _get(self) -> str:
        r = self.client.get(URL, params={"s": self.symbol, "i": "d"})
        r.raise_for_status()
        return r.text

    def candles(self, granularity: Granularity, count: int) -> pd.DataFrame:
        if granularity is not Granularity.D:
            raise DataQualityError("Stooq spot gold is daily only")
        return closed_only(parse_csv(self._get()), granularity).tail(count)

    def quote(self) -> tuple[Quote, bool]:
        df = self.candles(Granularity.D, 1)
        last = float(df["close"].iloc[-1])
        t = (df.index[-1] + pd.Timedelta(days=1)).to_pydatetime()
        return Quote(time=t, bid=last - self.assumed_spread / 2, ask=last + self.assumed_spread / 2), True

    def close(self) -> None:
        self.client.close()
