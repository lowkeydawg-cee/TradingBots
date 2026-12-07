"""Price readings from every XAU/USD source, behind one interface.

Roles:
- execution: the app's own market data source (MARKET_DATA_SOURCE; a broker/demo feed when one is configured, Yahoo
  today). It is the ONLY source simulated orders and decisions ever use;
- reference: independent providers (Twelve Data, Alpha Vantage) used only to check the execution price.

Each reading records provider, instrument, bid, ask, mid, the source's own timestamp, when it was received, how long
the request took, how old the price was, the granularity, the provider status and any error. Readings are compared,
never averaged. API keys never appear in a stored error message.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

INSTRUMENT = "XAU/USD"


@dataclass
class SourceSnapshot:
    provider: str
    role: str
    instrument: str = INSTRUMENT
    bid: float | None = None
    ask: float | None = None
    mid: float | None = None
    price_time: datetime | None = None
    received_at: datetime | None = None
    latency_ms: float | None = None
    age_seconds: float | None = None
    granularity: str = "tick"
    provider_status: str = "ok"          # ok | error | rate_limited | terms_restricted | not_configured
    error_status: str = ""

    @property
    def ok(self) -> bool:
        return self.provider_status == "ok" and self.mid is not None

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("price_time", "received_at"):
            d[k] = d[k].isoformat() if d[k] else None
        return d


class ProviderError(Exception):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


def error_kind(status_code: int | None, message: str = "") -> str:
    """Rate limits and plan/terms refusals are told apart from plain failures."""
    m = message.lower()
    if status_code == 429 or any(w in m for w in ("rate limit", "frequency", "too many", "calls per", "per day")):
        return "rate_limited"
    if status_code in (401, 403) or any(w in m for w in ("premium", "plan", "terms", "not available on", "upgrade",
                                                           "subscription", "invalid api key", "apikey")):
        return "terms_restricted"
    return "error"


def _http_error(exc: Exception) -> ProviderError:
    """Describes an HTTP failure WITHOUT the URL (a URL may carry an API key)."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return ProviderError(error_kind(code), f"HTTP {code}")
    return ProviderError("error", type(exc).__name__)


class PriceSource(ABC):
    name = "base"

    @abstractmethod
    def _read(self) -> tuple[float | None, float | None, float, datetime | None]:
        """(bid, ask, mid, source timestamp). Raises ProviderError."""

    def snapshot(self, role: str, now: Callable[[], datetime] | None = None) -> SourceSnapshot:
        clock = now or (lambda: datetime.now(UTC))
        t0 = time.perf_counter()
        snap = SourceSnapshot(provider=self.name, role=role)
        try:
            bid, ask, mid, ts = self._read()
            snap.bid, snap.ask, snap.mid, snap.price_time = bid, ask, round(mid, 3), ts
        except ProviderError as exc:
            snap.provider_status, snap.error_status = exc.status, exc.message[:200]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            e = _http_error(exc) if isinstance(exc, httpx.HTTPError) else ProviderError("error", type(exc).__name__)
            snap.provider_status, snap.error_status = e.status, e.message[:200]
        snap.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        snap.received_at = clock()
        if snap.price_time is not None:
            snap.age_seconds = round((snap.received_at - snap.price_time).total_seconds(), 1)
        return snap


class ExecutionSource(PriceSource):
    """Wraps the app's own market data provider (its quote is what the paper executor fills at)."""

    def __init__(self, provider: Any) -> None:
        self.provider, self.name = provider, provider.name

    def _read(self) -> tuple[float | None, float | None, float, datetime | None]:
        try:
            q, _ = self.provider.quote()
        except httpx.HTTPError as exc:
            raise _http_error(exc) from None
        except Exception as exc:  # the provider's own errors (DataQualityError, ...)
            raise ProviderError("error", f"{type(exc).__name__}: {str(exc)[:120]}") from None
        bid, ask = float(q.bid), float(q.ask)
        return bid, ask, (bid + ask) / 2, q.time


class TwelveDataSource(PriceSource):
    """Spot XAU/USD last price from Twelve Data (free key). No bid/ask on this endpoint."""

    name = "twelvedata"
    URL = "https://api.twelvedata.com/quote"

    def __init__(self, api_key: str, client: httpx.Client | None = None) -> None:
        self.client = client or httpx.Client(timeout=15)
        self.headers = {"Authorization": f"apikey {api_key}"}       # header, so the key is never in a URL

    def _read(self) -> tuple[float | None, float | None, float, datetime | None]:
        r = self.client.get(self.URL, params={"symbol": INSTRUMENT, "interval": "1min"}, headers=self.headers)
        if r.status_code >= 400:
            raise ProviderError(error_kind(r.status_code, r.text[:200]), f"HTTP {r.status_code}")
        d = r.json()
        if d.get("status") == "error" or "close" not in d:
            msg = str(d.get("message", "no price"))[:160]
            raise ProviderError(error_kind(int(d.get("code") or 0) or None, msg), msg)
        ts = datetime.fromtimestamp(int(d["last_quote_at"]) if d.get("last_quote_at")
                                    else int(d["timestamp"]) + 60, UTC)    # end of the latest one-minute bar
        return None, None, float(d["close"]), ts


class BinancePaxgSource(PriceSource):
    """PAX Gold (PAXG/USDT) best bid and ask from Binance's public market-data API (no key, no account).

    PAXG is a token backed by one ounce of gold, not spot XAU/USD: it trades 24/7 and usually sits a little below or
    above spot. The agreement check removes that steady gap with its rolling-median basis, so only a sudden jump
    shows. The book has no timestamp, so the time is when the book was read (a live order book)."""

    name = "binance_paxg"
    URL = "https://data-api.binance.vision/api/v3/ticker/bookTicker"

    def __init__(self, client: httpx.Client | None = None, now: Callable[[], datetime] | None = None) -> None:
        self.client = client or httpx.Client(timeout=15)
        self.now = now or (lambda: datetime.now(UTC))

    def _read(self) -> tuple[float | None, float | None, float, datetime | None]:
        r = self.client.get(self.URL, params={"symbol": "PAXGUSDT"})
        if r.status_code >= 400:
            raise ProviderError(error_kind(r.status_code, r.text[:200]), f"HTTP {r.status_code}")
        d = r.json()
        bid, ask = float(d["bidPrice"]), float(d["askPrice"])
        if bid <= 0 or ask < bid:
            raise ProviderError("error", f"bad PAXG book: bid {bid} ask {ask}")
        return bid, ask, (bid + ask) / 2, self.now()


class AlphaVantageSource(PriceSource):
    """Spot XAU/USD exchange rate (with bid and ask) from Alpha Vantage (free key, 25 calls a day on the free plan).
    The key has to travel in the URL here, so errors are reported by HTTP status only."""

    name = "alphavantage"
    URL = "https://www.alphavantage.co/query"

    def __init__(self, api_key: str, client: httpx.Client | None = None) -> None:
        self.key = api_key
        self.client = client or httpx.Client(timeout=15)

    def _read(self) -> tuple[float | None, float | None, float, datetime | None]:
        r = self.client.get(self.URL, params={"function": "CURRENCY_EXCHANGE_RATE", "from_currency": "XAU",
                                              "to_currency": "USD", "apikey": self.key})
        if r.status_code >= 400:
            raise ProviderError(error_kind(r.status_code), f"HTTP {r.status_code}")
        d = r.json()
        for k in ("Note", "Information", "Error Message"):
            if k in d:
                msg = str(d[k])[:160].replace(self.key, "***") if self.key else str(d[k])[:160]
                raise ProviderError(error_kind(None, msg) if k != "Error Message" else "error", msg)
        x = d["Realtime Currency Exchange Rate"]
        rate = float(x["5. Exchange Rate"])
        bid = float(x["8. Bid Price"]) if x.get("8. Bid Price") not in (None, "", "-") else None
        ask = float(x["9. Ask Price"]) if x.get("9. Ask Price") not in (None, "", "-") else None
        ts = datetime.fromisoformat(str(x["6. Last Refreshed"]).replace(" ", "T")).replace(tzinfo=UTC)
        mid = (bid + ask) / 2 if bid is not None and ask is not None else rate
        return bid, ask, mid, ts


def build_references(settings: Any) -> list[PriceSource]:
    names = [x.strip().lower() for x in str(settings.reference_sources or "").split(",") if x.strip()]
    out: list[PriceSource] = []
    own = str(getattr(settings, "market_data_source", "") or "").lower()
    for n in names:
        if n == own:
            continue                      # never check the execution source against itself
        if n == "binance_paxg":
            out.append(BinancePaxgSource())
        elif n == "twelvedata" and settings.twelvedata_api_key.get_secret_value():
            out.append(TwelveDataSource(settings.twelvedata_api_key.get_secret_value()))
        elif n == "alphavantage" and settings.alphavantage_api_key.get_secret_value():
            out.append(AlphaVantageSource(settings.alphavantage_api_key.get_secret_value()))
    return out


def configured_references(settings: Any) -> list[str]:
    own = str(getattr(settings, "market_data_source", "") or "").lower()
    return [n for n in (x.strip().lower() for x in str(settings.reference_sources or "").split(",") if x.strip())
            if n != own]
