"""XAU_USD prices from OANDA's PRACTICE (demo) server. Refuses any other host.

Optional: OANDA does not accept customers from every country (not Rwanda, for example). Without a demo token,
use MARKET_DATA_SOURCE=yahoo.
"""

from __future__ import annotations

from urllib.parse import urlparse

import httpx
import pandas as pd

from app.domain.enums import INSTRUMENT, Granularity
from app.domain.errors import BrokerError, DataQualityError, SafetyError
from app.domain.schemas import Quote
from app.market_data.base import OHLCV, MarketDataProvider, closed_only, http_retry
from app.settings import OANDA_PRACTICE_HOST


def practice_client(base_url: str, token: str) -> httpx.Client:
    if urlparse(base_url).hostname != OANDA_PRACTICE_HOST:
        raise SafetyError(f"refusing to talk to {base_url}: only {OANDA_PRACTICE_HOST} (demo) is allowed")
    if not token:
        raise SafetyError("no OANDA demo token")
    return httpx.Client(base_url=base_url, timeout=20,
                        headers={"Authorization": f"Bearer {token}", "Accept-Datetime-Format": "RFC3339"})


class OandaPracticeData(MarketDataProvider):
    name = "oanda"
    has_bid_ask = True

    def __init__(self, base_url: str, token: str, account_id: str, client: httpx.Client | None = None) -> None:
        self.client = client or practice_client(base_url, token)
        self.account_id = account_id

    @http_retry
    def _get(self, path: str, params: dict[str, str]) -> dict:
        r = self.client.get(path, params=params)
        if r.status_code >= 400 and r.status_code not in (429, 500, 502, 503, 504):
            raise BrokerError(f"OANDA practice answered {r.status_code}: {r.text[:200]}")
        r.raise_for_status()
        return r.json()

    def candles(self, granularity: Granularity, count: int) -> pd.DataFrame:
        data = self._get(f"/v3/instruments/{INSTRUMENT}/candles",
                         {"granularity": granularity.value, "count": str(min(count + 1, 5000)), "price": "M"})
        rows = [(c["time"], *(float(c["mid"][k]) for k in "ohlc"), float(c.get("volume", 0)))
                for c in data.get("candles", []) if c.get("complete")]
        if not rows:
            raise DataQualityError("OANDA returned no closed candles")
        df = pd.DataFrame(rows, columns=["time", *OHLCV])
        df.index = pd.to_datetime(df.pop("time"), utc=True)
        return closed_only(df, granularity).tail(count)

    def quote(self) -> tuple[Quote, bool]:
        if not self.account_id:
            raise BrokerError("OANDA_DEMO_ACCOUNT_ID is needed for live quotes")
        p = self._get(f"/v3/accounts/{self.account_id}/pricing", {"instruments": INSTRUMENT})["prices"][0]
        t = pd.Timestamp(p["time"]).tz_convert("UTC").to_pydatetime()       # RFC3339 with nanoseconds
        return Quote(time=t, bid=float(p["bids"][0]["price"]), ask=float(p["asks"][0]["price"])), False

    def close(self) -> None:
        self.client.close()
