"""Daily SPOT gold (XAU/USD) from Twelve Data's free plan, used only as the SECOND source that cross-checks Yahoo.

Needs a free API key (TWELVEDATA_API_KEY in .env). The key travels in the Authorization header, never in the URL,
so it cannot end up in an error message, a log or the data-quality table. No bid/ask: the configured spread is
assumed. Stooq turned out to block automated downloads from the laptop (a JavaScript browser check), so this is the
second source that works there.
"""

from __future__ import annotations

from typing import Any

import httpx
import pandas as pd

from app.domain.enums import Granularity
from app.domain.errors import DataQualityError
from app.domain.schemas import Quote
from app.market_data.base import MarketDataProvider, closed_only, http_retry

URL = "https://api.twelvedata.com/time_series"
INTERVALS = {Granularity.D: "1day", Granularity.H4: "4h", Granularity.H1: "1h"}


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


class TwelveDataGold(MarketDataProvider):
    name = "twelvedata"

    def __init__(self, api_key: str, assumed_spread: float, symbol: str = "XAU/USD",
                 client: httpx.Client | None = None) -> None:
        if not api_key:
            raise DataQualityError("TWELVEDATA_API_KEY is not set")
        self.assumed_spread, self.symbol = assumed_spread, symbol
        self.client = client or httpx.Client(timeout=30)
        self._headers = {"Authorization": f"apikey {api_key}"}

    @http_retry
    def _get(self, interval: str, count: int) -> Any:
        r = self.client.get(URL, params={"symbol": self.symbol, "interval": interval, "outputsize": min(count, 5000),
                                         "timezone": "UTC", "format": "JSON"}, headers=self._headers)
        r.raise_for_status()
        return r.json()

    def candles(self, granularity: Granularity, count: int) -> pd.DataFrame:
        interval = INTERVALS.get(granularity)
        if interval is None:
            raise DataQualityError(f"Twelve Data cross-check supports {', '.join(g.value for g in INTERVALS)} only")
        return closed_only(parse_json(self._get(interval, count + 1)), granularity).tail(count)

    def quote(self) -> tuple[Quote, bool]:
        df = self.candles(Granularity.D, 1)
        last = float(df["close"].iloc[-1])
        t = (df.index[-1] + pd.Timedelta(days=1)).to_pydatetime()
        return Quote(time=t, bid=last - self.assumed_spread / 2, ask=last + self.assumed_spread / 2), True

    def close(self) -> None:
        self.client.close()
