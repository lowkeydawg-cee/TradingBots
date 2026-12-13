"""Twelve Data as the main price source: fresh quote time, free-plan budget, paged history, PAXG reference."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pandas as pd
import pytest

from app.context.sources import BinancePaxgSource, build_references, configured_references
from app.domain.enums import Granularity
from app.domain.errors import ConfigurationError, DataQualityError
from app.market_data.twelvedata_adapter import Budget, TwelveDataGold
from app.settings import validate_startup

T0 = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.t = T0.timestamp()

    def __call__(self) -> float:
        return self.t


def _bars(n: int, end: datetime) -> list[dict[str, Any]]:
    return [{"datetime": (end - timedelta(minutes=5 * i)).strftime("%Y-%m-%d %H:%M:%S"), "open": "4200",
             "high": "4201", "low": "4199", "close": "4200.5"} for i in range(n)]       # newest first, like the API


def _client(handler: Any, seen: list[httpx.Request]) -> httpx.Client:
    def h(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=handler(req))
    return httpx.Client(transport=httpx.MockTransport(h))


def test_quote_uses_the_source_minute_not_the_fetch_time() -> None:
    seen: list[httpx.Request] = []
    stamp = int((T0 - timedelta(minutes=1)).timestamp())
    p = TwelveDataGold("k", 0.4, client=_client(lambda r: {"symbol": "XAU/USD", "close": "4200.0",
                                                           "timestamp": stamp}, seen), clock=Clock())
    q, assumed = p.quote()
    assert q.time == T0 and assumed is True and q.ask - q.bid == pytest.approx(0.4)
    assert seen[0].url.params["interval"] == "1min" and "k" not in str(seen[0].url.params.get("apikey", ""))
    p.quote()
    assert len(seen) == 1                                      # cached for 30 s: no second request


def test_budget_refuses_instead_of_breaking_the_free_plan() -> None:
    clock = Clock()
    b = Budget(per_minute=8, per_day=10, clock=clock)
    for _ in range(8):
        b.spend()
    with pytest.raises(DataQualityError, match="a minute"):
        b.spend()
    assert b.wait_seconds() > 0
    clock.t += 61
    assert b.wait_seconds() == 0
    b.spend()
    b.spend()
    with pytest.raises(DataQualityError, match="a day"):
        b.spend()


def test_budget_is_shared_between_processes_and_imports_leave_room(tmp_path) -> None:  # type: ignore[no-untyped-def]
    clock = Clock()
    ledger = tmp_path / "budget.json"
    worker = Budget(per_minute=8, per_day=800, clock=clock, path=ledger)
    importer = Budget(per_minute=8, per_day=800, clock=clock, path=ledger)   # another process, same key
    for _ in range(5):
        importer.spend(background=True)
    with pytest.raises(DataQualityError, match="5 requests a minute"):
        importer.spend(background=True)                      # an import stops at 8 - 3 ...
    assert importer.wait_seconds(background=True) > 0
    for _ in range(3):
        worker.spend()                                       # ... so live prices still get their 3
    with pytest.raises(DataQualityError, match="8 requests a minute"):
        worker.spend()                                       # both counted in one ledger
    clock.t += 61
    worker.spend()


def test_history_pages_back_and_paces_itself() -> None:
    seen: list[httpx.Request] = []
    clock, waits = Clock(), []

    def handler(req: httpx.Request) -> dict[str, Any]:
        end = pd.Timestamp(req.url.params["end_date"], tz=UTC) if "end_date" in req.url.params else pd.Timestamp(T0)
        start = pd.Timestamp(req.url.params["start_date"], tz=UTC)
        rows = [r for r in _bars(12_000, T0) if start <= pd.Timestamp(r["datetime"], tz=UTC) <= end]
        return {"status": "ok", "values": rows[:5000]}

    def pace(s: float) -> None:
        waits.append(s)
        clock.t += s

    p = TwelveDataGold("k", 0.0, client=_client(handler, seen), clock=clock,
                       budget=Budget(per_minute=2, clock=clock))
    start = T0 - timedelta(days=40)
    df = p.history(Granularity.M5, start=start, end=T0, pace=pace)
    assert df.index.is_monotonic_increasing and not df.index.duplicated().any()
    assert df.index[0] == pd.Timestamp(start) and df.index[-1] == pd.Timestamp(T0)
    assert len(df) == 40 * 24 * 12 + 1 and len(seen) == 3 and waits      # 5000 + 5000 + 1521, waited for the limit
    with pytest.raises(DataQualityError):
        p.candles(Granularity.M10, 5)


def test_main_source_settings_and_references(make_settings: Any) -> None:
    with pytest.raises(ConfigurationError):
        validate_startup(make_settings(MARKET_DATA_SOURCE="twelvedata"))
    s = make_settings(MARKET_DATA_SOURCE="twelvedata", TWELVEDATA_API_KEY="td-secret-1",
                      REFERENCE_SOURCES="twelvedata,binance_paxg")
    validate_startup(s)
    from app.container import build_provider
    from app.risk.limits import load_instrument
    assert isinstance(build_provider(s, load_instrument(s.instruments_config)), TwelveDataGold)
    assert configured_references(s) == ["binance_paxg"]                   # never checked against itself
    assert [r.name for r in build_references(s)] == ["binance_paxg"]


def test_paxg_reference_reads_a_two_sided_book() -> None:
    seen: list[httpx.Request] = []
    src = BinancePaxgSource(client=_client(lambda r: {"symbol": "PAXGUSDT", "bidPrice": "4175.10",
                                                      "askPrice": "4175.30"}, seen), now=lambda: T0)
    snap = src.snapshot("reference", now=lambda: T0)
    assert snap.ok and snap.bid == 4175.10 and snap.ask == 4175.30 and snap.price_time == T0
    bad = BinancePaxgSource(client=_client(lambda r: {"bidPrice": "10", "askPrice": "5"}, []), now=lambda: T0)
    assert not bad.snapshot("reference", now=lambda: T0).ok


def test_weekend_and_daily_break_prints_are_not_market_prices() -> None:
    from app.market_data.quality_service import in_trading_hours, market_open
    idx = pd.date_range("2026-12-04 20:00", "2026-12-08 00:00", freq="5min", tz=UTC)     # Fri evening to Mon
    mask = in_trading_hours(idx, 300)
    expected = [market_open((t + pd.Timedelta(seconds=150)).to_pydatetime()) for t in idx]
    assert mask.tolist() == expected
    assert not mask[idx.weekday == 5].any()                               # nothing on Saturday
    assert mask[(idx >= pd.Timestamp("2026-12-07 00:00", tz=UTC))].any()   # Sunday evening New York open onward


def test_no_repeat_requests_while_the_market_is_shut() -> None:
    seen: list[httpx.Request] = []
    clock = Clock()
    clock.t = datetime(2026, 12, 12, 9, 0, tzinfo=UTC).timestamp()          # Saturday: gold is closed
    friday_close = datetime(2026, 12, 11, 21, 55)
    p = TwelveDataGold("k", 0.4, client=_client(lambda r: {"status": "ok", "values": _bars(10, friday_close)}, seen),
                       clock=clock)
    p.candles(Granularity.M5, 5)
    for hours in (1, 10, 30):                                                 # still the weekend
        clock.t = datetime(2026, 12, 12, 9, 0, tzinfo=UTC).timestamp() + hours * 3600
        p.candles(Granularity.M5, 5)
    assert len(seen) == 1
    clock.t = datetime(2026, 12, 14, 9, 0, tzinfo=UTC).timestamp()           # Monday, open again: asks afresh
    p.candles(Granularity.M5, 5)
    assert len(seen) == 2
    clock.t += 120                                                            # open market: normal 60 s cache
    p.candles(Granularity.M5, 5)
    assert len(seen) == 3
