"""Forward record: each finished day is logged once, never re-scored, and compared with the past test."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.backtesting import forward

CFG = {"start": "2026-11-30", "timeframes": ["M5", "H1"], "strategies": ["ema_atr_benchmark_v1"],
       "catch_up_days": 3, "drift": {"min_trades": 3, "expectancy_gap_r": 0.3}}


def _m5(days: int, end: datetime) -> pd.DataFrame:
    idx = pd.date_range(end - timedelta(days=days), end, freq="5min", tz=UTC, inclusive="left")
    rng = np.random.default_rng(3)
    close = 4200 + np.cumsum(rng.normal(0, 1.2, len(idx))) + 15 * np.sin(np.arange(len(idx)) / 150)
    op = np.r_[close[0], close[:-1]]
    hi, lo = np.maximum(op, close) + 0.6, np.minimum(op, close) - 0.6
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close, "volume": 0.0}, index=idx)


def test_days_are_logged_once_and_never_rescored(make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    path = tmp_path / "log.jsonl"
    now = datetime(2026, 12, 4, 6, 0, tzinfo=UTC)                     # Friday morning
    m5 = _m5(45, now)
    out = forward.run_once(c, now=now, path=path, cfg=CFG, m5=m5)
    assert out["logged"] == ["2026-11-30", "2026-12-01", "2026-12-02"]  # catch-up limit 3
    first = path.read_text()
    again = forward.run_once(c, now=now, path=path, cfg=CFG, m5=m5)
    assert again["logged"] == ["2026-12-03"] and path.read_text().startswith(first)   # appended, never rewritten
    assert forward.record_day(date(2026, 12, 1), [], {}, path) is False
    rows = [r for d in forward._read(path) for r in d["rows"]]
    assert {r["timeframe"] for r in rows} == {"M5", "H1"} and all(r["version"] for r in rows)
    assert sum(r["trades"] for r in rows) > 0                        # the check below is not vacuous
    for d in forward._read(path):
        day = pd.Timestamp(d["day"], tz=UTC)
        for r in d["rows"]:
            for t in r.get("detail") or []:
                assert day <= pd.Timestamp(t["entry_time"]) < day + pd.Timedelta(days=1)


def test_waits_for_the_day_to_be_complete(make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    now = datetime(2026, 12, 2, 6, 0, tzinfo=UTC)
    m5 = _m5(40, datetime(2026, 12, 1, 12, 0, tzinfo=UTC))           # data stops in the middle of Dec 1
    out = forward.run_once(c, now=now, path=tmp_path / "log.jsonl", cfg=CFG, m5=m5)
    assert out["logged"] == ["2026-11-30"]


def test_summary_flags_drift_only_after_enough_trades(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "log.jsonl"
    row: dict[str, Any] = {"strategy": "ema_atr_benchmark_v1", "version": "1", "timeframe": "M15"}
    forward.record_day(date(2026, 12, 1), [{**row, "r": [-1.0, -1.0], "pnl": -100.0}], {}, path)
    past = {"standalone": {"results": [{"strategy": "ema_atr_benchmark_v1", "timeframe": "M15",
                                        "evaluated_on": "validation", "validation": {"expectancy_r": 0.4}}]}}
    s = forward.summary(path, past, CFG)
    assert s["rows"][0]["status"].startswith("collecting")
    forward.record_day(date(2026, 12, 2), [{**row, "r": [-1.0], "pnl": -50.0}], {}, path)
    s = forward.summary(path, past, CFG)
    assert s["rows"][0]["status"].startswith("DRIFT") and s["rows"][0]["past_expectancy_r"] == 0.4
    assert s["last_day"] == "2026-12-02" and s["yesterday"][0]["timeframe"] == "M15"


def test_fast_pool_lookup_matches_the_full_rescan() -> None:
    """The speed-ups in the SMC detector must not change any decision: open_pools with precomputed breaks gives
    the same levels as the original bar-by-bar rescan."""
    import copy

    from app.indicators.volatility import atr
    from app.strategy.smc import concepts as smc
    df = _m5(20, datetime(2026, 12, 1, tzinfo=UTC))
    pools = smc.liquidity_pools(df, atr(df, 14), 3, 3)
    fast = copy.deepcopy(pools)
    smc.mark_breaks(fast, df)
    c = df["close"].to_numpy(float)
    for t in range(50, len(df), 37):
        for side in (smc.UP, smc.DOWN):
            assert smc.open_pools(pools, t, side, c[t], df) == smc.open_pools(fast, t, side, c[t], df)


def test_slow_trades_settle_before_the_day_is_written(make_container, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    path = tmp_path / "leaders.jsonl"
    cfg = {**CFG, "start": "2026-12-01", "settle_max_days": 14}
    open_row = [{"strategy": "x", "version": "1", "timeframe": "H1", "trades": 0, "still_open": 1, "r": []}]
    monkeypatch.setattr(forward, "day_result", lambda *a, **k: open_row)
    m5 = _m5(45, datetime(2026, 12, 4, 6, 0, tzinfo=UTC))
    young = forward.run_once(c, now=datetime(2026, 12, 4, 6, 0, tzinfo=UTC), path=path, cfg=cfg, m5=m5)
    assert young["logged"] == [] and young["waiting_for_open_trades"] == ["2026-12-01"] and not path.exists()
    old = forward.run_once(c, now=datetime(2026, 12, 15, 6, 0, tzinfo=UTC), path=path, cfg=cfg,
                           m5=_m5(60, datetime(2026, 12, 15, 6, 0, tzinfo=UTC)))
    assert old["logged"][0] == "2026-12-01"                           # written once it is 14 days old


def test_leaders_config_points_at_frozen_strategies() -> None:
    from app.strategy import catalog
    cfg = forward.load_config(forward.LEADERS_CONFIG)
    for sid in cfg["strategies"]:
        spec = catalog.get(sid)
        assert spec.info.get("league") is True and spec.version == "1.0.0"
    assert cfg["log"] != "data/forward/log.jsonl" and cfg["settle_max_days"] > 0


def test_friday_is_written_after_the_close_not_on_monday(make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    cfg = {**CFG, "start": "2026-12-11"}                              # a Friday
    friday_close = datetime(2026, 12, 11, 22, 0, tzinfo=UTC)          # 17:00 New York: gold closes for the weekend
    m5 = _m5(40, friday_close)
    out = forward.run_once(c, now=datetime(2026, 12, 12, 11, 0, tzinfo=UTC), path=tmp_path / "log.jsonl", cfg=cfg,
                           m5=m5)
    assert out["logged"] == ["2026-12-11"]
    # an ordinary weekday whose data simply stops early still waits (the market was open after the last candle)
    assert not forward.day_complete(_m5(40, datetime(2026, 12, 10, 20, 0, tzinfo=UTC)), date(2026, 12, 10),
                                    datetime(2026, 12, 11, 6, 0, tzinfo=UTC))
    assert not forward.day_complete(m5, date(2026, 12, 11), datetime(2026, 12, 11, 23, 0, tzinfo=UTC))  # not over


KS = {"first_trades": 30, "max_avg_r": 0.0, "max_drawdown_pct": 15, "r_pct": 0.5}


def test_kill_switch_limits() -> None:
    assert not forward.kill_switch([-1.0] * 29, KS)["tripped"]           # 14.5% fall, under 30 trades: not yet
    ks = forward.kill_switch([-1.0] * 30, KS)
    assert ks["tripped"] and "drawdown 15%" in ks["reason"]               # 30R = 15% of the account
    ks = forward.kill_switch([1.0, -1.1] * 15, KS)                        # 30 trades, average -0.05R, small fall
    assert ks["tripped"] and ks["reason"].startswith("average") and ks["max_drawdown_r"] < 3
    assert not forward.kill_switch([1.0, -0.9] * 15, KS)["tripped"]       # positive average: keeps going
    assert forward.kill_switch([], KS) == {"tripped": False, "reason": None, "trades": 0, "max_drawdown_r": 0.0,
                                           "max_drawdown_pct": 0.0}


def test_kill_switch_stops_reminders_once_and_resume_counts_afresh(make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path, state = tmp_path / "log.jsonl", tmp_path / "ks.json"
    row: dict[str, Any] = {"strategy": "donchian_momentum_v1", "version": "1.0.0", "timeframe": "H1"}
    for i in range(30):
        forward.record_day(date(2026, 12, 1) + timedelta(days=i), [{**row, "r": [-1.0], "pnl": -50.0}], {}, path)
    cfg = {**CFG, "kill_switch": KS}
    s = forward.summary(path, None, cfg)
    assert s["rows"][0]["status"].startswith("STOPPED") and s["rows"][0]["kill_switch"]["tripped"]
    c = make_container()
    before = len(c.notifier.sent)
    assert forward.apply_kill_switch(c, s, state) == ["donchian_momentum_v1:H1"]
    assert forward.apply_kill_switch(c, s, state) == ["donchian_momentum_v1:H1"]
    assert len(c.notifier.sent) == before + 1                             # one alert, not one per pass
    from app.strategy import league
    assert league._stopped(state) == {"donchian_momentum_v1:H1"}
    resumed = {**cfg, "kill_switch": {**KS, "resumed": {"donchian_momentum_v1:H1": "2026-12-28"}}}
    s2 = forward.summary(path, None, resumed)
    assert not s2["rows"][0]["kill_switch"]["tripped"] and s2["rows"][0]["kill_switch"]["trades"] == 3
    forward.apply_kill_switch(c, s2, state)
    assert league._stopped(state) == set()


def test_leaders_kill_switch_is_set() -> None:
    ks = forward.load_config(forward.LEADERS_CONFIG)["kill_switch"]
    assert (ks["first_trades"], ks["max_avg_r"], ks["max_drawdown_pct"], ks["r_pct"]) == (30, 0.0, 15, 0.5)
