"""Round-two strategy ideas and research runs on other markets."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.backtesting import experiment as ex
from app.backtesting import markets
from app.domain.enums import Decision, Granularity
from app.market_data import quality_service as qs
from app.market_data.synthetic import synthetic_candles
from app.risk.limits import load_instrument, load_limits
from app.settings import ROOT
from app.strategy import catalog, ideas_v2
from tests.unit.test_timeframe_experiment import FAR, m5_market

BUY, SELL = Decision.BUY.value, Decision.SELL.value


def _day_m15(day: str, asia: tuple[float, float], london: list[float]) -> pd.DataFrame:
    """M15 candles from 00:00 UTC: 28 Asian candles inside [low, high], then the given London closes."""
    lo, hi = asia
    rows = [(lo + 1, hi, lo, lo + 1) for _ in range(28)]
    prev = lo + 1
    for c in london:
        rows.append((prev, max(prev, c) + 0.1, min(prev, c) - 0.1, c))
        prev = c
    idx = pd.date_range(f"{day} 00:00", periods=len(rows), freq="15min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=0.0)


def test_asia_range_breakout_first_break_of_the_day_only() -> None:
    warm = synthetic_candles(80, Granularity.M15, seed=1, end="2026-11-30 23:45")
    day = _day_m15("2026-12-01", (100.0, 104.0), [103.0, 105.0, 106.0, 99.0, 98.0])
    df = pd.concat([warm, day])
    out = ideas_v2.asia_range_breakout(df, df, Granularity.M15, Granularity.M15, ideas_v2.AsiaRangeParams())
    sig = out[out["decision"].isin([BUY, SELL])]
    sig = sig[sig.index >= "2026-12-01"]
    assert list(sig["decision"]) == [BUY]                       # 105 breaks 104; later moves are ignored
    t = sig.index[0]
    assert t == pd.Timestamp("2026-12-01 07:15", tz="UTC")
    row = sig.iloc[0]
    assert row["stop"] < row["entry"] < row["target"]
    assert row["entry"] - row["stop"] >= 102.0 - 102.0         # stop at the midpoint or wider (ATR floor)


def test_asia_range_needs_most_of_the_range_candles() -> None:
    warm = synthetic_candles(80, Granularity.M15, seed=1, end="2026-11-30 23:45")
    day = _day_m15("2026-12-01", (100.0, 104.0), [105.0])
    day = day.drop(day.index[2:20])                            # most of the Asian session missing
    df = pd.concat([warm, day])
    out = ideas_v2.asia_range_breakout(df, df, Granularity.M15, Granularity.M15, ideas_v2.AsiaRangeParams())
    assert not out.loc[out.index >= "2026-12-01", "decision"].isin([BUY, SELL]).any()


@pytest.mark.parametrize("sid", list(ideas_v2.IDEAS))
def test_ideas_never_look_ahead_and_have_sane_stops(sid: str) -> None:
    fn, p = ideas_v2.IDEAS[sid]
    df = synthetic_candles(3000, Granularity.M15, seed=5, end="2026-11-27 20:00")
    full = fn(df, df, Granularity.M15, Granularity.M15, p)
    for cut in (1500, 2400):
        part = fn(df.iloc[:cut], df.iloc[:cut], Granularity.M15, Granularity.M15, p)
        assert (full["decision"].iloc[:cut].to_numpy() == part["decision"].to_numpy()).all()
    sig = full[full["decision"].isin([BUY, SELL])]
    s = np.where(sig["decision"] == BUY, 1.0, -1.0)
    assert ((sig["entry"] - sig["stop"]) * s > 0).all() and ((sig["target"] - sig["entry"]) * s > 0).all()


def test_ideas_are_versioned_and_kept_out_of_the_league() -> None:
    specs = {s.id: s for s in catalog.all_strategies()}
    for sid in ideas_v2.IDEAS:
        assert specs[sid].version == "1.0.0"
        # only the one that passed the holdout (2026-12-10) joins the league, on its tested timeframe
        if sid == "donchian_momentum_v1":
            assert specs[sid].info.get("league") is True and specs[sid].info.get("league_timeframes") == ["H1"]
        else:
            assert specs[sid].info.get("league") is False
    cfg = ex.load_config(ROOT / "config" / "experiment_v2.yaml")
    assert cfg["strategies"] == list(ideas_v2.IDEAS)
    base = ex.load_config()
    for k in ("costs", "cost_scenarios", "evidence_gate", "splits", "holdout", "ranking"):
        assert cfg[k] == base[k]                                 # identical rules for round two


def test_market_calendars() -> None:
    sat = datetime(2026, 12, 5, 15, tzinfo=UTC)
    sun_fx = datetime(2026, 12, 6, 22, 30, tzinfo=UTC)          # 17:30 New York: FX open, gold not yet
    assert not qs.market_open(sat) and not qs.market_open(sun_fx)
    with qs.calendar("crypto"):
        assert qs.market_open(sat) and qs.in_trading_hours(pd.DatetimeIndex([sat]), 300).all()
    with qs.calendar("fx"):
        assert qs.market_open(sun_fx) and not qs.market_open(sat)
        assert qs.in_trading_hours(pd.DatetimeIndex([sun_fx]), 300).all()
    assert not qs.market_open(sat)                              # back to gold afterwards
    with pytest.raises(ValueError), qs.calendar("moon"):
        pass


def test_binance_rows_are_indexed_by_open_time() -> None:
    rows = [[1764547200000, "1", "2", "0.5", "1.5", "10", 1764547499999, "0", 1, "0", "0", "0"]]
    df = markets.parse_binance(rows)
    assert df.index[0] == pd.Timestamp("2025-12-01 00:00", tz="UTC") and df.iloc[0]["close"] == 1.5


def test_candle_store_merges_without_duplicates(tmp_path: Path) -> None:
    a = synthetic_candles(50, Granularity.M5, seed=1, end="2026-12-01 10:00")
    markets.save_candles("TEST", a.iloc[:30], tmp_path)
    markets.save_candles("TEST", a.iloc[20:], tmp_path)
    back = markets.load_candles("TEST", tmp_path)
    assert len(back) == 50 and np.allclose(back["close"].to_numpy(), a["close"].to_numpy())


def test_costs_in_basis_points_scale_with_price(monkeypatch: pytest.MonkeyPatch) -> None:
    m = markets.market("BTCUSDT")
    cfg = markets.experiment_config(m)
    assert cfg["costs"]["spread_bp"] == 12 and cfg["spread_widening"] is None and cfg["waterfall"] is False
    seen: list[np.ndarray] = []
    real = ex.run_backtest

    def spy(df: pd.DataFrame, *a: Any, spread_by_bar: Any = None, **kw: Any) -> Any:
        if spread_by_bar is not None:
            seen.append(np.asarray(spread_by_bar) / df["close"].to_numpy()[:len(spread_by_bar)])
        return real(df, *a, spread_by_bar=spread_by_bar, **kw)
    monkeypatch.setattr(ex, "run_backtest", spy)
    limits = markets.limits_for(m, load_limits(ROOT / "config" / "risk.yaml"))
    inst = markets.instrument_for(m, load_instrument(ROOT / "config" / "instruments.yaml"))
    small = {**cfg, "strategies": ["ema_atr_benchmark_v1"], "timeframes": ["M15"], "top_down": []}
    ex.run(m5_market(5000), limits, inst, None, "synthetic", now=FAR, cfg=small, check_lookahead=False)
    ratios = np.concatenate(seen)
    levels = set(np.round(ratios[ratios > 0] * 1e4, 6))
    assert 12.0 in levels and min(levels) == pytest.approx(12 * 0.7)    # 12 bp of price at central, 0.7x optimistic


def test_pinned_cuts_and_the_frozen_holdout_design() -> None:
    m5 = m5_market(3000)
    cfg = ex.load_config(ROOT / "config" / "holdout_donchian_v1.yaml")
    assert cfg["strategies"] == ["donchian_momentum_v1"] and cfg["timeframes"] == ["M30", "H1"]
    assert cfg["holdout"]["sealed"] is False
    base = ex.load_config(ROOT / "config" / "experiment_v2.yaml")
    for k in ("costs", "cost_scenarios", "evidence_gate", "splits", "ranking"):
        assert cfg[k] == base[k]                                 # only the strategy list, timeframes and seal differ
    v, o = m5.index[1000], m5.index[2000]
    pinned = {**cfg, "splits": {**cfg["splits"], "pinned": {"validation_from": str(v), "out_of_sample_from": str(o)}}}
    cuts = ex.cuts_for(m5, pinned)
    assert (cuts.validation, cuts.out_of_sample) == (v, o)
    assert ex.cuts_for(m5, cfg).validation != v                  # without a pin the fractions decide


def test_momentum_basket_design_is_the_frozen_rule_everywhere() -> None:
    cfg = ex.load_config(ROOT / "config" / "experiment_momentum_markets.yaml")
    assert cfg["strategies"] == ["donchian_momentum_v1"] and cfg["timeframes"] == ["M30", "H1"]
    assert cfg["holdout"]["sealed"] is True                      # each market keeps its own unseen months
    ms = markets.load_config()["markets"]
    assert {"EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "XAGUSD", "BTCUSDT", "ETHUSDT"} <= set(ms)
    for key, m in ms.items():
        assert m["calendar"] in qs.CALENDARS and m["spread_bp"] > 0, key
        mc = markets.experiment_config(m, cfg)
        assert mc["strategies"] == cfg["strategies"] and mc["costs"]["spread_bp"] == m["spread_bp"]


def test_empty_downloads_and_hole_filling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = markets.parse_binance([])
    markets.save_candles("NONE", empty, tmp_path)                 # every month refused: no crash, nothing stored
    assert markets.load_candles("NONE", tmp_path).empty
    full = synthetic_candles(288 * 25, Granularity.M5, seed=2, end="2026-03-31 23:55")
    march = (datetime(2026, 3, 1, tzinfo=UTC), datetime(2026, 4, 1, tzinfo=UTC))
    assert markets.month_coverage(full, *march) > 0.6
    assert markets.month_coverage(empty, *march) == 0.0
    asked: list[str] = []

    class Fake:
        def __init__(self, *a: Any, **k: Any) -> None: ...

        def history(self, g: Any, a: datetime, b: datetime) -> pd.DataFrame:
            asked.append(f"{a:%Y-%m}")
            if a.month == 2:
                raise RuntimeError("Twelve Data free-plan limit: 650 requests a day reached")
            return empty

        def close(self) -> None: ...
    from app.market_data import twelvedata_adapter
    monkeypatch.setattr(twelvedata_adapter, "TwelveDataGold", Fake)
    _, failed = markets.fetch_twelvedata("X/Y", "k", datetime(2026, 1, 1, tzinfo=UTC),
                                         datetime(2026, 5, 1, tzinfo=UTC), log=lambda m: None, have=full)
    assert asked == ["2026-01", "2026-02"]                        # March is stored; stops at the daily limit
    assert any("daily request limit" in f for f in failed)


def test_thirty_minute_base_gives_the_same_candles_as_five_minute_data() -> None:
    m5 = m5_market(3000)
    m30 = ex.aggregate(m5, Granularity.M30, FAR).candles
    for g in (Granularity.M30, Granularity.H1):
        a = ex.aggregate(m5, g, FAR).candles
        b = ex.aggregate(m30, g, FAR, Granularity.M30).candles
        pd.testing.assert_frame_equal(a, b, check_freq=False)
    with pytest.raises(ValueError):
        ex.aggregate(m30, Granularity.M15, FAR, Granularity.M30)     # never builds finer candles than the base


def test_thirty_minute_markets_store_and_download_in_bigger_chunks(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("GBPUSD", "USDJPY", "AUDUSD", "XAGUSD"):
        assert markets.base_of(key) is Granularity.M30
        assert markets.data_path(key).name == f"{key}-M30.csv.gz"
    assert markets.base_of("EURUSD") is Granularity.M5 and markets.base_of("BTCUSDT") is Granularity.M5
    asked: list[tuple[str, str]] = []

    class Fake:
        def __init__(self, *a: Any, **k: Any) -> None: ...

        def history(self, g: Any, a: datetime, b: datetime) -> pd.DataFrame:
            asked.append((g.value, f"{a:%Y-%m}"))
            return markets.parse_binance([])

        def close(self) -> None: ...
    from app.market_data import twelvedata_adapter
    monkeypatch.setattr(twelvedata_adapter, "TwelveDataGold", Fake)
    markets.fetch_twelvedata("X/Y", "k", datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC),
                             log=lambda m: None, base_g=Granularity.M30)
    assert asked == [("M30", "2025-01"), ("M30", "2025-05"), ("M30", "2025-09")]   # 3 requests for a year, not 12


def test_experiment_runs_on_a_thirty_minute_base() -> None:
    m30 = ex.aggregate(m5_market(12000), Granularity.M30, FAR).candles
    cfg = ex.load_config(ROOT / "config" / "experiment_momentum_markets.yaml")
    cfg = {**cfg, "base_timeframe": "M30", "waterfall": False}
    limits, inst = load_limits(ROOT / "config" / "risk.yaml"), load_instrument(ROOT / "config" / "instruments.yaml")
    rep = ex.run(m30, limits, inst, None, "synthetic", now=FAR, cfg=cfg, check_lookahead=True)
    assert rep["base_timeframe"] == "M30" and rep["data_quality"]["coverage"] > 0.9
    assert [(r["combination"], r["lookahead_check"]) for r in rep["standalone"]["results"]] == [
        ("M30", "passed"), ("H1", "passed")]
    with pytest.raises(ValueError, match="five-minute entry"):
        ex.run(m30, limits, inst, None, "synthetic", now=FAR,
               cfg={**cfg, "top_down": [{"bias": "H1", "setup": "M30", "entry": True}]}, check_lookahead=False)


def test_crypto_holdout_design_differs_only_in_timeframe_and_seal() -> None:
    cfg = ex.load_config(ROOT / "config" / "holdout_momentum_crypto.yaml")
    base = ex.load_config(ROOT / "config" / "experiment_momentum_markets.yaml")
    assert cfg["timeframes"] == ["H1"] and cfg["holdout"]["sealed"] is False
    assert cfg["strategies"] == base["strategies"] == ["donchian_momentum_v1"]
    for k in set(base) - {"timeframes", "holdout"}:
        assert cfg[k] == base[k], k


def _daily(n: int, seed: int = 5) -> pd.DataFrame:
    idx = pd.bdate_range(end="2026-12-10", periods=n, tz="UTC")
    rng = np.random.default_rng(seed)
    close = 1.2 * np.exp(np.cumsum(rng.normal(0, 0.006, n)) + 0.15 * np.sin(np.arange(n) / 90))
    op = np.r_[close[0], close[:-1]]
    hi, lo = np.maximum(op, close) * 1.003, np.minimum(op, close) * 0.997
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close, "volume": 0.0}, index=idx)


def test_daily_currency_test_uses_the_frozen_rule_and_charges_financing(tmp_path: Path) -> None:
    cfg = ex.load_config(ROOT / "config" / "experiment_momentum_daily.yaml")
    basket = ex.load_config(ROOT / "config" / "experiment_momentum_markets.yaml")
    assert cfg["strategies"] == basket["strategies"] and cfg["timeframes"] == ["D"]
    assert cfg["holdout"]["sealed"] is True and cfg["spread_widening"] is None
    for k in ("cost_scenarios", "evidence_gate", "splits", "ranking"):
        assert cfg[k] == basket[k], k
    markets.save_candles("EURUSD", _daily(6000), tmp_path, Granularity.D)
    limits, inst = load_limits(ROOT / "config" / "risk.yaml"), load_instrument(ROOT / "config" / "instruments.yaml")
    rep = markets.run("EURUSD", limits, inst, None, folder=tmp_path, base_cfg=cfg, check_lookahead=True,
                      folder_out=tmp_path / "out", base_override=Granularity.D)
    assert rep["base_timeframe"] == "D" and rep["market"]["financing_bp_per_day"] == 0.5
    assert rep["same_for_all"]["financing_usd_per_day"] > 0                 # ~0.5 bp of a 1.2 price, per unit per day
    row = rep["standalone"]["results"][0]
    assert row["combination"] == "D" and row["lookahead_check"] == "passed"
    assert rep["data_quality"]["coverage"] > 0.95                            # weekends are not counted as missing


def test_gold_daily_history_is_a_research_market() -> None:
    m = markets.market("XAUUSD")
    assert markets.base_of("XAUUSD") is Granularity.D and m["calendar"] == "gold" and m["source"] == "twelvedata"
    assert markets.data_path("XAUUSD").name == "XAUUSD-D.csv.gz"
