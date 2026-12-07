"""Strategy league: side-by-side pretend accounts and the entry reminders."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from app.backtesting import compare as comparison
from app.domain.enums import Granularity
from app.strategy import league
from app.workers import market_worker


def cfg(df: pd.DataFrame, **alerts: Any) -> dict[str, Any]:
    return {"start": str(df.index[-250].date()), "timeframes": ["D"], "history": {"D": 1500}, "min_trades": 30,
            "bench_after": 15, "alerts": {"entries": True, "setting_up": False, "quiet_hours": [],
                                          "timezone": "Africa/Kigali", **alerts}}


@pytest.fixture
def setup(make_container, tmp_path: Path):  # type: ignore[no-untyped-def]
    c = make_container()
    market_worker.run_once(c, count=1500)
    df = c.candles.load(Granularity.D, limit=1500)
    paths = {"snapshot": tmp_path / "league.json", "alerted": tmp_path / "alerted.json"}
    return c, df, paths


def test_every_strategy_gets_a_scoreboard_row(setup) -> None:  # type: ignore[no-untyped-def]
    c, df, paths = setup
    now = (df.index[-1] + pd.Timedelta(days=10)).to_pydatetime()        # candles too old: no reminders
    out = league.run_once(c, now=now, cfg=cfg(df), refresh=False, **paths)
    assert out == {"strategies": 4, "alerts": 0}
    snap = league.latest_snapshot(paths["snapshot"])
    ids = {r["id"] for r in snap["rows"]}
    assert ids == {"ema_atr_benchmark_v1", "ema_trend", "vol_breakout", "mean_reversion"}   # no SMC on daily
    start = pd.Timestamp(cfg(df)["start"], tz="UTC")
    for r in snap["rows"]:
        assert r["status"] in ("ready", "proving", "benched") and r["needed"] == 30
        assert all(pd.Timestamp(x["time"]) >= start for x in r["recent"])
    assert c.notifier.sent == []


def _force_buy(monkeypatch: pytest.MonkeyPatch, strategy: str) -> None:
    real = comparison.decisions_for

    def fake(spec, df, g, params, blackout):  # type: ignore[no-untyped-def]
        dec = real(spec, df, g, params, blackout)
        if spec.id == strategy:
            close = float(df["close"].iloc[-1])
            dec.iloc[-1, dec.columns.get_loc("decision")] = "BUY"
            dec.iloc[-1, dec.columns.get_loc("entry")] = close
            dec.iloc[-1, dec.columns.get_loc("stop")] = close - 20
            dec.iloc[-1, dec.columns.get_loc("target")] = close + 40
        return dec
    monkeypatch.setattr(comparison, "decisions_for", fake)


def test_fresh_entry_sends_one_reminder_with_levels_and_size(setup, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    c, df, paths = setup
    _force_buy(monkeypatch, "ema_trend")
    now = (df.index[-1] + pd.Timedelta(days=1, hours=1)).to_pydatetime()
    out = league.run_once(c, now=now, cfg=cfg(df), refresh=False, **paths)
    assert out["alerts"] == 1
    title, body = c.notifier.sent[-1]
    assert title == "Gold BUY: EMA trend, daily"
    assert "stop" in body and "2.0R" in body and "about 2.5 oz" in body and "Demo only" in body
    league.run_once(c, now=now, cfg=cfg(df), refresh=False, **paths)          # same candle: no repeat
    assert len(c.notifier.sent) == 1


def test_the_live_strategy_on_its_own_timeframe_is_not_alerted_twice(setup, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    c, df, paths = setup
    _force_buy(monkeypatch, "vol_breakout")
    now = (df.index[-1] + pd.Timedelta(days=1, hours=1)).to_pydatetime()
    assert league.run_once(c, now=now, cfg=cfg(df), refresh=False, **paths)["alerts"] == 0


def test_quiet_hours_hold_reminders(setup, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    c, df, paths = setup
    _force_buy(monkeypatch, "ema_trend")
    now = (df.index[-1] + pd.Timedelta(days=1, hours=1)).to_pydatetime()
    local = now.astimezone(__import__("zoneinfo").ZoneInfo("Africa/Kigali")).hour
    quiet = cfg(df, quiet_hours=[local, (local + 2) % 24])
    assert league.run_once(c, now=now, cfg=quiet, refresh=False, **paths)["alerts"] == 0


def test_quiet_hours_wrap_past_midnight() -> None:
    c = {"alerts": {"quiet_hours": [23, 6], "timezone": "UTC"}}
    assert league._quiet(c, datetime(2026, 12, 7, 2, tzinfo=UTC))
    assert league._quiet(c, datetime(2026, 12, 7, 23, 30, tzinfo=UTC))
    assert not league._quiet(c, datetime(2026, 12, 7, 12, tzinfo=UTC))
    assert not league._quiet({"alerts": {"quiet_hours": []}}, datetime(2026, 12, 7, 2, tzinfo=UTC))


def test_league_api_reads_the_snapshot(make_container, monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from fastapi.testclient import TestClient

    from app.main import create_app
    snap = tmp_path / "l.json"
    snap.write_text('{"rows": [{"id": "ema_trend"}], "start": "2026-12-07"}')
    monkeypatch.setattr(league, "SNAPSHOT", snap)
    monkeypatch.setattr(league.latest_snapshot, "__defaults__", (snap,))
    with TestClient(create_app(make_container()), client=("127.0.0.1", 5)) as tc:
        assert tc.get("/api/league").json()["rows"][0]["id"] == "ema_trend"
