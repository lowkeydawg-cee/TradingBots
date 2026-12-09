"""Deriv price adapter (market data only), the provenance manifest and the provider choice."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.domain.enums import Granularity
from app.domain.errors import DataQualityError
from app.market_data import manifest
from app.market_data.deriv_adapter import DerivGold

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


class FakeWS:
    """Answers Deriv requests from a list of M5 candles and one tick; records everything sent."""

    def __init__(self, candles: list[dict[str, Any]], fail_first: bool = False, error: dict | None = None) -> None:
        self.candles, self.sent, self.queue = candles, [], []
        self.fail_first, self.error = fail_first, error

    def send(self, message: str) -> None:
        req = json.loads(message)
        self.sent.append(req)
        if self.fail_first:
            self.fail_first = False
            raise ConnectionError("dropped")
        out: dict[str, Any] = {"req_id": req["req_id"]}
        if self.error:
            out["error"] = self.error
        elif "ticks" in req:
            out["tick"] = {"bid": 4201.1, "ask": 4201.5, "quote": 4201.3, "epoch": int(T0.timestamp()),
                           "symbol": "frxXAUUSD"}
        elif "ticks_history" in req:
            end = req["end"] if req["end"] != "latest" else 10**12
            rows = [r for r in self.candles if r["epoch"] <= end
                    and ("start" not in req or r["epoch"] >= req["start"])]
            out["candles"] = rows[-req["count"]:]
        elif "active_symbols" in req:
            out["active_symbols"] = [{"symbol": "frxXAUUSD", "display_name": "Gold/USD", "pip": 0.01,
                                      "exchange_is_open": 1, "is_trading_suspended": 0}]
        self.queue.append(json.dumps({"req_id": -1, "noise": True}))   # an unrelated message first
        self.queue.append(json.dumps(out))

    def recv(self, timeout: float | None = None) -> str:
        return self.queue.pop(0)

    def close(self) -> None:
        pass


def _candles(n: int, end: datetime = T0) -> list[dict[str, Any]]:
    out = []
    for i in range(n):
        t = end - timedelta(minutes=5 * (n - i))
        p = 4200 + np.sin(i / 7)
        out.append({"epoch": int(t.timestamp()), "open": p, "high": p + 1, "low": p - 1, "close": p + 0.2})
    return out


def _src(ws: FakeWS) -> DerivGold:
    return DerivGold(connect=lambda app_id, timeout: ws)


def test_quote_has_real_bid_ask_and_source_time() -> None:
    ws = FakeWS([])
    q, assumed = _src(ws).quote()
    assert (q.bid, q.ask, assumed) == (4201.1, 4201.5, False) and q.time == T0
    assert DerivGold.has_bid_ask is True


def test_history_pages_back_and_stays_in_order() -> None:
    ws = FakeWS(_candles(12_000))
    df = _src(ws).history(Granularity.M5, count=11_000)
    assert len(df) == 11_000 and df.index.is_monotonic_increasing and not df.index.duplicated().any()
    assert sum(1 for r in ws.sent if "ticks_history" in r) == 3       # 5000 + 5000 + 1000
    start = T0 - timedelta(days=20)
    part = _src(FakeWS(_candles(12_000))).history(Granularity.M5, start=start, end=T0)
    assert part.index[0] >= pd.Timestamp(start) and len(part) == 20 * 24 * 12


def test_market_data_only_never_authorises_or_trades() -> None:
    ws = FakeWS(_candles(100))
    s = _src(ws)
    s.quote()
    s.candles(Granularity.M5, 50)
    s.metadata()
    keys = {k for r in ws.sent for k in r}
    assert keys <= {"ticks", "ticks_history", "style", "granularity", "end", "count", "adjust_start_time", "start",
                    "active_symbols", "req_id"}
    assert not keys & {"authorize", "buy", "sell", "proposal", "transfer_between_accounts", "cashier"}


def test_errors_and_reconnect() -> None:
    with pytest.raises(DataQualityError, match="RateLimit"):
        _src(FakeWS([], error={"code": "RateLimit", "message": "too many"})).quote()
    ws = FakeWS([], fail_first=True)
    q, _ = _src(ws).quote()                     # the first send fails, one reconnect succeeds
    assert q.bid == 4201.1
    with pytest.raises(DataQualityError):
        _src(FakeWS([])).history(Granularity.M5, count=10)            # no candles at all


def test_metadata() -> None:
    m = _src(FakeWS([])).metadata()
    assert m["market_open"] is True and m["trading_suspended"] is False and "not tick-complete" in m["limitations"]


def test_manifest_records_gaps_duplicates_and_bad_bars(tmp_path) -> None:  # type: ignore[no-untyped-def]
    df = pd.DataFrame(_candles(300))
    df.index = pd.to_datetime(df.pop("epoch"), unit="s", utc=True)
    raw = pd.concat([df.drop(df.index[[50, 51, 52]]), df.iloc[[10]]])   # a 3-bar hole and a duplicate
    raw.iloc[100, raw.columns.get_loc("high")] = raw.iloc[100]["low"] - 5
    m = manifest.build(raw, "deriv", "frxXAUUSD", Granularity.M5, bid_ask=False, construction="test",
                       terms="t", limitations="l")
    assert m["duplicate_bars"] == 1 and m["invalid_ohlc_bars"] == 1 and m["missing_bars"] == 3
    assert m["missing_intervals"] == [[str(df.index[50]), str(df.index[52])]]
    assert m["timezone"] == "UTC" and "no bid/ask" in m["price_basis"] and m["coverage"] < 1
    path = manifest.save(m, tmp_path)
    again = manifest.latest("deriv", Granularity.M5, tmp_path)
    assert path.is_file() and again and again["manifest_hash"] and again["content_hash"] == m["content_hash"]


def test_settings_and_container_accept_deriv(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.container import build_provider
    from app.risk.limits import load_instrument
    from app.settings import ROOT, Settings
    monkeypatch.setenv("MARKET_DATA_SOURCE", "deriv")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    p = build_provider(s, load_instrument(ROOT / "config" / "instruments.yaml"))
    assert isinstance(p, DerivGold) and p.app_id == "1089"


def test_experiment_dataset_never_mixes_providers(make_container) -> None:  # type: ignore[no-untyped-def]
    from app.backtesting import experiment
    from app.storage.database import session_scope
    from app.storage.repositories import CandleRepository
    c = make_container()
    df = pd.DataFrame(_candles(400))
    df.index = pd.to_datetime(df.pop("epoch"), unit="s", utc=True)
    other = df.iloc[:200].copy()
    other[["open", "high", "low", "close"]] += 50                  # a different provider, different prices
    with session_scope(c.sessions) as s:
        CandleRepository(s).upsert(Granularity.M5, df.assign(volume=0.0), "deriv")
        CandleRepository(s).upsert(Granularity.M5, other.shift(freq="-3D").assign(volume=0.0), "yahoo")
    m5, label = experiment.dataset(c, "both", provider="deriv")
    from app.market_data.quality_service import in_trading_hours
    open_bars = int(in_trading_hours(pd.DatetimeIndex(df.index), 300).sum())    # the daily break is left out
    assert open_bars < 400 and len(m5) == open_bars and "deriv" in label and float(m5["close"].max()) < 4210
