"""Twelve Data second source: parses candles, keeps the key out of the URL, fails clearly."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from app.container import build_secondary
from app.domain.enums import Granularity
from app.domain.errors import ConfigurationError, DataQualityError
from app.market_data.twelvedata_adapter import TwelveDataGold, parse_json
from app.settings import validate_startup

OK = {"meta": {"symbol": "XAU/USD", "interval": "1day"}, "status": "ok",
      "values": [{"datetime": "2026-12-04", "open": "2650.1", "high": "2671.0", "low": "2641.2", "close": "2660.5"},
                 {"datetime": "2026-12-03", "open": "2640.0", "high": "2655.0", "low": "2630.0", "close": "2650.1"},
                 {"datetime": "2026-12-03", "open": "2640.0", "high": "2655.0", "low": "2630.0", "close": "2650.1"}]}


def _client(payload: Any, seen: list[httpx.Request]) -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=payload)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_parses_sorted_unique_candles() -> None:
    df = parse_json(OK)
    assert list(df.index.strftime("%Y-%m-%d")) == ["2026-12-03", "2026-12-04"]
    assert df["close"].iloc[-1] == 2660.5 and (df["volume"] == 0).all()


def test_key_goes_in_header_not_url() -> None:
    seen: list[httpx.Request] = []
    p = TwelveDataGold("secret-key-123", 0.35, client=_client(OK, seen))
    df = p.candles(Granularity.D, 10)
    assert len(df) == 2
    assert "secret-key-123" not in str(seen[0].url)
    assert seen[0].headers["Authorization"] == "apikey secret-key-123"


def test_refusal_is_a_clear_error_without_the_key() -> None:
    seen: list[httpx.Request] = []
    p = TwelveDataGold("secret-key-123", 0.35,
                       client=_client({"status": "error", "code": 401, "message": "Invalid API key"}, seen))
    with pytest.raises(DataQualityError) as e:
        p.candles(Granularity.D, 10)
    assert "Invalid API key" in str(e.value) and "secret-key-123" not in str(e.value)


def test_unsupported_timeframe_and_missing_key() -> None:
    with pytest.raises(DataQualityError):
        TwelveDataGold("", 0.35)
    p = TwelveDataGold("k", 0.35, client=_client(OK, []))
    with pytest.raises(DataQualityError):
        p.candles(Granularity.M10, 10)            # Twelve Data has no 10-minute interval


def test_settings_need_the_key_and_container_builds_it(make_settings: Any) -> None:
    with pytest.raises(ConfigurationError):
        validate_startup(make_settings(SECONDARY_MARKET_DATA_SOURCE="twelvedata"))
    s = validate_startup(make_settings(SECONDARY_MARKET_DATA_SOURCE="twelvedata", TWELVEDATA_API_KEY="td-secret-999"))
    from app.risk.limits import load_instrument
    sec = build_secondary(s, load_instrument(s.instruments_config))
    assert isinstance(sec, TwelveDataGold)
    assert s.safe_summary()["twelvedata_key_set"] is True and "td-secret-999" not in str(s.safe_summary())
