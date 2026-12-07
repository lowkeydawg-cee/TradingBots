"""XAU/USD from Deriv's public price service, chosen by the owner (2026-12-07) as the primary demo price source,
because OANDA does not serve Rwanda.

What it uses: market data only, over Deriv's public WebSocket API (`ticks`, `ticks_history`, `active_symbols`)
with a public app id. There is NO login, NO account token, NO order call anywhere in this module, so it can never
place an order or touch money; orders stay with the paper executor.

What it gives:
- quote(): the latest tick's bid and ask (a real two-sided price, `has_bid_ask = True`) with the source timestamp;
- candles(): closed candles built by Deriv from its quotes (M1 to D), paged back with `ticks_history` (5000 a call);
- metadata(): instrument facts (pip size, market open, trading suspended).

Limitations, recorded in the data manifest and never hidden: the tick stream is the provider's sampled feed, not
every market trade; candles are built from Deriv's own quote prices (one price per tick, not separate bid and ask
candles), so historical spreads are still a model; Deriv's price may differ from other venues by a small amount.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol

import pandas as pd

from app.domain.enums import Granularity
from app.domain.errors import DataQualityError
from app.domain.schemas import Quote
from app.market_data.base import MarketDataProvider, closed_only

URL = "wss://ws.derivws.com/websockets/v3"
PUBLIC_APP_ID = "1089"          # Deriv's public test app id: market data only
SYMBOL = "frxXAUUSD"
MAX_PER_CALL = 5000
SECONDS = {Granularity.M5: 300, Granularity.M10: 600, Granularity.M15: 900, Granularity.M30: 1800,
           Granularity.H1: 3600, Granularity.H4: 14400, Granularity.D: 86400}
LIMITATIONS = ("Deriv's tick stream is a sampled feed, not every market trade (not tick-complete). Candles are built "
               "by Deriv from its own quote prices, not from separate bid and ask series, so historical spreads are "
               "modelled. Market data only: no account, no token, no orders.")


class Connection(Protocol):
    def send(self, message: str) -> None: ...
    def recv(self, timeout: float | None = None) -> str | bytes: ...
    def close(self) -> None: ...


def _connect(app_id: str, timeout: float) -> Connection:
    from websockets.sync.client import connect

    return connect(f"{URL}?app_id={app_id}", open_timeout=timeout, close_timeout=5)


class DerivError(DataQualityError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"Deriv {code}: {message[:160]}")
        self.code = code


class DerivGold(MarketDataProvider):
    name = "deriv"
    has_bid_ask = True

    def __init__(self, app_id: str = PUBLIC_APP_ID, symbol: str = SYMBOL, timeout: float = 20.0,
                 connect: Callable[[str, float], Connection] | None = None) -> None:
        self.app_id, self.symbol, self.timeout = app_id or PUBLIC_APP_ID, symbol, timeout
        self._connect = connect or _connect
        self._conn: Connection | None = None
        self._req = 0

    # --- transport --------------------------------------------------------------------------------------------
    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._req += 1
        payload = {**payload, "req_id": self._req}
        for attempt in (1, 2):                       # one reconnect if the socket dropped
            try:
                if self._conn is None:
                    self._conn = self._connect(self.app_id, self.timeout)
                self._conn.send(json.dumps(payload))
                while True:
                    data = json.loads(self._conn.recv(timeout=self.timeout))
                    if data.get("req_id") == payload["req_id"]:
                        break
                if "error" in data:
                    err = data["error"] or {}
                    raise DerivError(str(err.get("code", "error")), str(err.get("message", "")))
                return dict(data)
            except DerivError:
                raise
            except Exception as exc:  # network trouble: drop the socket and retry once
                self.close()
                if attempt == 2:
                    raise DataQualityError(f"Deriv unreachable: {type(exc).__name__}") from None
        raise DataQualityError("Deriv unreachable")

    # --- data ---------------------------------------------------------------------------------------------------
    def quote(self) -> tuple[Quote, bool]:
        t = self._call({"ticks": self.symbol})["tick"]
        bid, ask = float(t["bid"]), float(t["ask"])
        when = datetime.fromtimestamp(int(t["epoch"]), UTC)
        return Quote(time=when, bid=bid, ask=ask), False

    def metadata(self) -> dict[str, Any]:
        rows = self._call({"active_symbols": "brief"}).get("active_symbols") or []
        row = next((r for r in rows if r.get("symbol") == self.symbol), None)
        if row is None:
            raise DataQualityError(f"Deriv does not list {self.symbol}")
        return {"provider": self.name, "symbol": self.symbol, "display_name": row.get("display_name"),
                "pip": row.get("pip"), "market_open": bool(row.get("exchange_is_open")),
                "trading_suspended": bool(row.get("is_trading_suspended")), "limitations": LIMITATIONS}

    def history(self, granularity: Granularity, start: datetime | None = None, end: datetime | None = None,
                count: int = MAX_PER_CALL) -> pd.DataFrame:
        """Candles from `start` (or the last `count`) up to `end` (or now), paged back 5000 at a time."""
        sec = SECONDS.get(granularity)
        if sec is None:
            raise DataQualityError(f"Deriv candles: unsupported timeframe {granularity.value}")
        frames: list[pd.DataFrame] = []
        until: int | str = int(end.timestamp()) if end else "latest"
        need = count if start is None else 10**9
        got = 0
        while got < need:
            req: dict[str, Any] = {"ticks_history": self.symbol, "style": "candles", "granularity": sec,
                                   "end": until, "count": min(MAX_PER_CALL, need - got), "adjust_start_time": 1}
            if start is not None:
                req["start"] = int(start.timestamp())
            rows = self._call(req).get("candles") or []
            if not rows:
                break
            df = pd.DataFrame(rows)
            df.index = pd.to_datetime(df.pop("epoch").astype(int), unit="s", utc=True)
            frames.append(df[["open", "high", "low", "close"]].astype(float))
            got += len(df)
            first = int(df.index[0].timestamp())
            if len(rows) < req["count"] or (start is not None and first <= int(start.timestamp())):
                break
            until = first - 1
        if not frames:
            raise DataQualityError("Deriv sent no candles")
        out = pd.concat(frames).assign(volume=0.0)
        out = out[~out.index.duplicated(keep="last")].sort_index()
        if start is not None:
            out = out[out.index >= pd.Timestamp(start)]
        return out

    def candles(self, granularity: Granularity, count: int) -> pd.DataFrame:
        return closed_only(self.history(granularity, count=count + 1), granularity).tail(count)

    def close(self) -> None:
        if self._conn is not None:
            with contextlib.suppress(Exception):     # closing a dead socket is not an error
                self._conn.close()
            self._conn = None
