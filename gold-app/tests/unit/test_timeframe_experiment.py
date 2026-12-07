"""Proofs for the controlled multi-timeframe experiment (aggregation, look-ahead, identical costs, separation of
modes, sample-size warnings, missing data never reported as NO_TRADE, and the paper-entry hold)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.backtesting import experiment as ex
from app.backtesting.aggregation import aggregate, base_missing_events
from app.backtesting.engine import Costs
from app.domain.enums import Decision, Granularity
from app.market_data import quality_service as qs
from app.market_data.quality_service import market_open
from app.market_data.synthetic import synthetic_candles
from app.risk.limits import load_instrument, load_limits
from app.settings import ROOT

FAR = datetime(2030, 1, 1, tzinfo=UTC)


def m5_market(n: int = 6000, seed: int = 3) -> pd.DataFrame:
    df = synthetic_candles(n, Granularity.M5, seed=seed, end="2026-11-27 20:00")
    keep = [market_open((t + pd.Timedelta(minutes=2)).to_pydatetime()) for t in df.index]
    return df[keep]


def tiny() -> pd.DataFrame:
    idx = pd.date_range("2026-12-01 10:00", periods=12, freq="5min", tz="UTC")
    o = np.arange(12, dtype=float) + 100
    return pd.DataFrame({"open": o, "high": o + 2, "low": o - 1, "close": o + 0.5, "volume": 1.0}, index=idx)


@pytest.mark.parametrize("g,count", [(Granularity.M10, 6), (Granularity.M15, 4), (Granularity.M30, 2),
                                     (Granularity.H1, 1)])
def test_aggregation_is_correct(g: Granularity, count: int) -> None:
    df = tiny()
    out = aggregate(df, g, FAR).candles
    assert len(out) == count
    k = g.seconds // 300
    first = df.iloc[:k]
    row = out.iloc[0]
    assert out.index[0] == df.index[0]
    assert row["open"] == first["open"].iloc[0] and row["close"] == first["close"].iloc[-1]
    assert row["high"] == first["high"].max() and row["low"] == first["low"].min()
    assert row["volume"] == first["volume"].sum()


def test_incomplete_buckets_are_excluded_and_counted() -> None:
    df = tiny().drop(tiny().index[3])               # a hole at 10:15 while the market is open
    agg = aggregate(df, Granularity.M15, FAR)
    assert pd.Timestamp("2026-12-01 10:15", tz="UTC") not in agg.candles.index
    assert agg.incomplete_dropped == 1
    assert len(base_missing_events(df)) == 1
    h1 = aggregate(df, Granularity.H1, FAR)
    assert h1.candles.empty and h1.incomplete_dropped == 1


def test_forming_candles_are_excluded() -> None:
    df = tiny()
    now = df.index[-1] + pd.Timedelta(minutes=2)    # the 10:55 five-minute candle is still forming
    assert aggregate(df, Granularity.H1, now).candles.empty
    assert len(aggregate(df, Granularity.M5, now).candles) == 11
    part = aggregate(df.iloc[:8], Granularity.H1, FAR)   # data ends inside the hour: forming, not missing
    assert part.candles.empty and part.forming_dropped == 1 and part.incomplete_dropped == 0


@pytest.mark.parametrize("sid", ["smc_balanced_v1", "ema_atr_benchmark_v1"])
@pytest.mark.parametrize("setup,bias,entry", [(Granularity.M15, None, False), (Granularity.M15, Granularity.H1, False),
                                              (Granularity.M15, Granularity.H1, True)])
def test_no_future_candle_is_used(sid: str, setup: Granularity, bias: Granularity | None, entry: bool) -> None:
    from app.strategy import catalog
    m5 = m5_market(4000)
    assert ex.lookahead_check(catalog.get(sid), m5, setup, bias, entry, None, sample=4000) == "passed"


def test_lookahead_check_catches_a_peek() -> None:
    from app.strategy import catalog
    spec = catalog.get("ema_atr_benchmark_v1")

    def peek(df: pd.DataFrame, h: Any, g: Any, hg: Any, p: Any, b: Any) -> pd.DataFrame:
        up = df["close"].shift(-4) > df["close"]            # uses a candle that has not happened yet
        dec = np.where(up, Decision.BUY.value, Decision.SELL.value)
        return pd.DataFrame({"decision": dec, "entry": df["close"], "stop": df["close"] - 5,
                             "target": df["close"] + 10, "atr": 2.0}, index=df.index)
    cheat = catalog.StrategySpec("cheat", "0", peek, spec.params)
    assert ex.lookahead_check(cheat, m5_market(4000), Granularity.M15, None, False, None).startswith("FAILED")


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    limits, inst = load_limits(ROOT / "config" / "risk.yaml"), load_instrument(ROOT / "config" / "instruments.yaml")
    return ex.run(m5_market(9000, seed=11), limits, inst, None, "synthetic", now=FAR, check_lookahead=False)


def test_identical_cost_assumptions(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, Costs, float]] = []
    real = ex.run_backtest

    def spy(df: pd.DataFrame, g: Granularity, limits: Any, inst: Any, hold: Any, costs: Costs, balance: float,
            **kw: Any) -> Any:
        seen.append((g.value, costs, balance))
        return real(df, g, limits, inst, hold, costs, balance, **kw)
    monkeypatch.setattr(ex, "run_backtest", spy)
    limits, inst = load_limits(ROOT / "config" / "risk.yaml"), load_instrument(ROOT / "config" / "instruments.yaml")
    ex.run(m5_market(5000), limits, inst, None, "synthetic", now=FAR, check_lookahead=False)
    base = ex.costs_from(ex.load_config())
    normal = {c for _, c, _ in seen if c == base}
    assert normal == {base}
    cfg = ex.load_config()
    from app.backtesting import costs_model
    allowed = {costs_model.costs_for(base, costs_model.scenario(cfg, n, f)) for n in cfg["cost_scenarios"]
               for f in (True, False)} | {Costs(0.0, 0.0, 0.0, 0.0), base.scaled(2.0)}
    assert all(c in allowed for _, c, _ in seen)          # only the declared scenarios, nothing ad hoc
    slow = {g: {c for gg, c, _ in seen if gg == g} for g in ("M15", "M30", "H1")}
    assert slow["M15"] == slow["M30"] == slow["H1"]       # identical cost scenarios for every slow timeframe
    assert {b for _, _, b in seen} == {10_000.0}
    assert {g for g, _, _ in seen} >= {"M5", "M10", "M15", "M30", "H1"}


def test_same_dates_for_every_timeframe(report: dict[str, Any]) -> None:
    p = report["periods"]
    assert p["validation_from"] < p["out_of_sample_from"]
    assert report["same_for_all"]["data_provider"] == "synthetic"


def test_standalone_and_top_down_are_not_mixed(report: dict[str, Any]) -> None:
    sa, td = report["standalone"], report["top_down"]
    assert {r["mode"] for r in sa["results"]} == {"standalone"}
    assert {r["mode"] for r in td["results"]} == {"top_down"}
    assert all(r["bias_timeframe"] is None for r in sa["results"])
    assert all(r["bias_timeframe"] for r in td["results"])
    sa_names = {(x["strategy"], x["combination"]) for x in sa["ranking"]}
    td_names = {(x["strategy"], x["combination"]) for x in td["ranking"]}
    assert not sa_names & td_names
    assert len(sa["results"]) == 3 * 5 and len(td["results"]) == 3 * 4
    assert {r["combination"] for r in td["results"]} == {
        "H1 bias -> M15 setup", "H1 bias -> M5 setup", "M30 bias -> M5 setup", "H1 bias -> M15 setup -> M5 entry"}


def test_insufficient_sample_warns(report: dict[str, Any]) -> None:
    small = [r for r in report["standalone"]["results"] + report["top_down"]["results"]
             if int(r["out_of_sample"].get("trades") or 0) < 30]
    assert small
    for r in small:
        assert r["sample_size"] == "exploratory"
        assert any("insufficient sample" in w for w in r["warnings"])
    assert ex.sample_label(30) == "preliminary" and ex.sample_label(150) == "meaningful"
    assert ex.sample_label(200) == "stronger evidence"


def test_fast_timeframes_carry_the_sensitivity_warning(report: dict[str, Any]) -> None:
    for r in report["standalone"]["results"]:
        has = any("more sensitive" in w for w in r["warnings"])
        assert has == (r["timeframe"] in ("M5", "M10"))


def test_ranking_ignores_win_rate_and_trade_count() -> None:
    cfg = ex.load_config()
    dq = {"missing_share": 0.0}
    busy = {"strategy": "a", "combination": "M5", "sample_size": "stronger evidence", "out_of_sample": {
        "trades": 400, "win_rate": 0.8, "expectancy_r": -0.05, "max_drawdown_pct": 0.1, "profit_factor": 0.9}}
    calm = {"strategy": "b", "combination": "H1", "sample_size": "preliminary", "out_of_sample": {
        "trades": 40, "win_rate": 0.3, "expectancy_r": 0.2, "max_drawdown_pct": 0.08, "profit_factor": 1.4}}
    assert [r["strategy"] for r in ex.rank([busy, calm], dq, cfg)] == ["b", "a"]


def test_missing_data_is_not_a_no_trade(report: dict[str, Any]) -> None:
    m5 = m5_market(3000)
    holes = m5.drop(m5.index[500:520])
    dq = ex.data_events(holes, {g: aggregate(holes, g, FAR) for g in (Granularity.M15, Granularity.H1)})
    assert dq["missing_m5_candles"] == 20 and dq["stale_events"] >= 1
    assert dq["incomplete_buckets_dropped"]["H1"] >= 1
    assert "never counted as a NO_TRADE" in dq["note"]
    # the aggregated candles simply do not exist for the hole: no decision (NO_TRADE or any other) is made there
    agg = aggregate(holes, Granularity.H1, FAR).candles
    hole_t = holes.index[499] + pd.Timedelta(minutes=30)
    assert hole_t.floor("1h") not in agg.index


def test_entry_on_m5_waits_for_the_setup_candle_to_close() -> None:
    m5 = tiny()
    setup = pd.DataFrame({"decision": [Decision.BUY.value], "entry": [101.0], "stop": [95.0], "target": [120.0],
                          "atr": [2.0]}, index=[m5.index[0]])
    out = ex.entry_on_m5(setup, Granularity.M15, m5)
    sig = out[out["decision"] == Decision.BUY.value]
    assert len(sig) == 1 and sig.index[0] >= m5.index[0] + pd.Timedelta(minutes=15)
    assert sig["stop"].iloc[0] == 95.0


def test_paper_entries_are_held_by_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qs, "HOLD_ENABLED", True)
    cfg = qs.load_config()
    assert cfg["hold_paper_entries"]["active"] is True
    df = synthetic_candles(400, Granularity.D, end="2026-12-03")
    q = qs.evaluate(df, Granularity.D, None, "yahoo", "twelvedata", orders_allowed=True,
                    now=datetime(2026, 12, 4, 12, tzinfo=UTC))
    assert q.paper_entries_held and not q.paper_execution_allowed
    assert "multi-timeframe evaluation" in q.message
