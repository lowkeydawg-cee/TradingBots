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
    paths = {"snapshot": tmp_path / "league.json", "alerted": tmp_path / "alerted.json",
             "kill_switch": tmp_path / "kill_switch.json", "reminders_folder": tmp_path / "reminders"}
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


def test_kill_switch_stops_that_strategys_reminders(setup, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    c, df, paths = setup
    _force_buy(monkeypatch, "ema_trend")
    paths["kill_switch"].write_text('{"ema_trend:D": {"reason": "test"}}')
    now = (df.index[-1] + pd.Timedelta(days=1, hours=1)).to_pydatetime()
    assert league.run_once(c, now=now, cfg=cfg(df), refresh=False, **paths)["alerts"] == 0
    snap = league.latest_snapshot(paths["snapshot"])
    assert [r["kill_switch_stopped"] for r in snap["rows"] if r["id"] == "ema_trend"] == [True]


def test_entry_reminder_has_taken_and_skipped_buttons(setup, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import json

    import httpx

    from app import reminders
    c, df, paths = setup
    _force_buy(monkeypatch, "ema_trend")
    posts: list[httpx.Request] = []
    c.notifier.topic, c.notifier.client = "secret-topic", httpx.Client(transport=httpx.MockTransport(
        lambda req: posts.append(req) or httpx.Response(200)))
    now = (df.index[-1] + pd.Timedelta(days=1, hours=1)).to_pydatetime()
    assert league.run_once(c, now=now, cfg=cfg(df), refresh=False, **paths)["alerts"] == 1
    head = posts[-1].headers["Actions"]
    sent = [json.loads(x) for x in (paths["reminders_folder"] / "sent.jsonl").read_text().splitlines()]
    rid = sent[0]["id"]
    assert f"body=taken {rid}" in head and f"body=skipped {rid}" in head and "secret-topic-replies" in head
    assert sent[0]["strategy"] == "ema_trend" and sent[0]["side"] == "BUY"
    # the phone posts "taken <id>" to the reply topic; the worker reads it once
    closed = datetime.fromisoformat(sent[0]["candle_closed_at"])
    stream = "\n".join(json.dumps(m) for m in [
        {"id": "a1", "event": "open"},
        {"id": "a2", "event": "message", "time": int(closed.timestamp()) + 600, "message": f"taken {rid}"},
        {"id": "a3", "event": "message", "time": int(closed.timestamp()) + 900, "message": f"skipped {rid}"},
        {"id": "a4", "event": "message", "time": 1, "message": "taken nosuchid"}])
    seen: list[httpx.Request] = []
    poll = httpx.Client(transport=httpx.MockTransport(lambda req: seen.append(req) or httpx.Response(200, text=stream)))
    out = reminders.run_once(c, now=now, folder=paths["reminders_folder"], client=poll)
    assert out == {"answers": 1} and seen[0].url.params["since"] == "24h"
    assert reminders.run_once(c, now=now, folder=paths["reminders_folder"], client=poll) == {"answers": 0}
    assert seen[1].url.params["since"] == "a4"                     # continues after the last message read
    row = reminders.summary(paths["reminders_folder"])["rows"][0]
    assert (row["reminders"], row["taken"], row["skipped"], row["no_answer"]) == (1, 1, 0, 0)
    assert row["median_minutes_late"] == 10.0                      # first tap counts; ten minutes after the close
