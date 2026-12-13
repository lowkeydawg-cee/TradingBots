"""Every SMC building block against its written definition (docs/smc.md), plus causality and the comparison
harness. Hand-made candles keep each rule visible; synthetic candles are only used for causality checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.backtesting.anti_leakage import assert_no_lookahead
from app.backtesting.compare import accept, buy_and_hold, compare, save_versions
from app.backtesting.engine import Costs, run_backtest
from app.domain.enums import Granularity as G
from app.market_data.base import resample
from app.market_data.synthetic import synthetic_candles
from app.risk.limits import load_instrument, load_limits
from app.settings import ROOT
from app.strategy import catalog
from app.strategy.smc import concepts as smc
from app.strategy.smc.strategy import SMCParams, _gaps, analyze, latest

UP, DOWN = smc.UP, smc.DOWN


def bars(closes: list[float], highs: list[float] | None = None, lows: list[float] | None = None,
         opens: list[float] | None = None, start: str = "2026-03-02 08:00", freq: str = "1h") -> pd.DataFrame:
    c = np.array(closes, float)
    o = np.array(opens, float) if opens else np.concatenate([[c[0]], c[:-1]])
    h = np.array(highs, float) if highs else np.maximum(o, c) + 0.1
    lo = np.array(lows, float) if lows else np.minimum(o, c) - 0.1
    idx = pd.date_range(start, periods=len(c), freq=freq, tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 0.0}, index=idx)


def one(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=df.index)


def st(n: int, **arrays: np.ndarray) -> smc.Structure:
    base = {"trend": np.zeros(n, int), "event": np.zeros(n, int), "broken_level": np.full(n, np.nan),
            "protected": np.full(n, np.nan), "last_high": np.full(n, np.nan), "last_low": np.full(n, np.nan),
            "choch_invalidated": np.zeros(n, bool), "swing_high_bar": np.full(n, -1),
            "swing_low_bar": np.full(n, -1)}
    base.update(arrays)
    return smc.Structure(**base)


# --- 1. swings ----------------------------------------------------------------------------------------------------
def test_swing_high_needs_strictly_higher_left_and_is_known_only_after_right_bars() -> None:
    high = np.array([1, 2, 5, 3, 2, 4, 4, 1], float)
    low = high - 0.5
    s = [x for x in smc.swings(high, low, 2, 2) if x.kind == UP]
    # bar 5 (4 >= the 4 after it) is a swing; bar 6 is not (4 is not strictly above the 4 before it)
    assert [(x.bar, x.price, x.known_at) for x in s] == [(2, 5.0, 4), (5, 4.0, 7)]


def test_swings_on_a_prefix_never_change() -> None:
    df = synthetic_candles(400, G.H1, seed=4)
    h, lo = df["high"].to_numpy(), df["low"].to_numpy()
    full = smc.swings(h, lo, 3, 3)
    for cut in (150, 300):
        part = smc.swings(h[:cut], lo[:cut], 3, 3)
        assert part == [x for x in full if x.known_at < cut]


# --- 2-4. structure: BOS, CHoCH, invalidation -------------------------------------------------------------------
def test_bos_then_choch_then_invalidation() -> None:
    # swing high 10 (bar 2) and swing low 5 (bar 5); bar 8 closes above 10 -> first break = BOS up
    highs = [6, 8, 10, 8, 7, 6, 7, 9, 11.5, 11, 10, 9, 8, 7, 9, 11.8, 12]
    lows = [5.5, 7, 9, 7, 6, 5, 6, 8, 10, 10, 9, 8, 7, 6, 7, 9, 11]
    closes = [6, 7.5, 9.5, 7.5, 6.5, 5.5, 6.5, 8.5, 11, 10.5, 9.5, 8.5, 7.5, 6.5, 8, 11.5, 11.9]
    df = bars(closes, highs, lows)
    s = smc.structure(df, one(df), 1, 1, 0.0)
    assert s.event[8] == 1 and s.broken_level[8] == 10 and s.trend[8] == UP
    assert s.protected[8] == 5                       # the low the break leg started from
    # swing low 6 (bar 13) is confirmed at bar 14; no close is below it here, so no down-break yet
    assert (s.event[9:] >= 0).all()


def test_choch_is_flagged_against_the_trend_and_invalidated_by_a_close_beyond_its_protected_swing() -> None:
    #           0    1    2    3    4    5    6    7    8    9   10   11   12   13
    closes = [10, 12, 14, 12, 11, 12.5, 16, 14, 13, 10.5, 12, 13.5, 12, 17]
    df = bars(closes)
    s = smc.structure(df, one(df), 1, 1, 0.0)
    assert s.event[6] == 1 and s.trend[8] == UP          # first break only establishes the trend: BOS
    assert s.event[9] == -2 and s.trend[9] == DOWN        # close below the protected low 10.9 = CHoCH down
    assert s.protected[9] == pytest.approx(16.1)          # its protected swing is the high the leg came from
    # bar 13 closes above 16.1 before any bearish BOS: the CHoCH is invalidated, the trend returns to bullish,
    # and the same close above the 13.6 swing high is then an ordinary bullish BOS
    assert s.choch_invalidated[13] and s.event[13] == 1 and s.trend[13] == UP


def test_structure_is_causal() -> None:
    df = synthetic_candles(500, G.H1, seed=9)
    a = one(df)
    full = smc.structure(df, a, 2, 2, 0.0)
    part = smc.structure(df.iloc[:300], a.iloc[:300], 2, 2, 0.0)
    for f in ("trend", "event", "choch_invalidated", "swing_high_bar"):
        assert np.array_equal(getattr(full, f)[:300], getattr(part, f))


# --- 5-7. equal levels, pools, sweeps ---------------------------------------------------------------------------
def test_equal_highs_form_one_pool_at_the_higher_price() -> None:
    highs = [5, 6, 10, 7, 6, 7, 10.05, 7, 6, 5]
    df = bars([h - 0.5 for h in highs], highs, [h - 1 for h in highs])
    pools = smc.liquidity_pools(df, one(df), 1, 1, eq_tol_atr=0.1)
    eq = [p for p in pools if p.equal and p.side == UP]
    assert len(eq) == 1 and eq[0].price == 10.05 and eq[0].touches == [2, 6]


def test_sweep_is_wick_through_and_close_back_inside_but_a_close_through_is_a_break() -> None:
    df = bars([100.5, 100.5, 100.5], highs=[101, 101, 101], lows=[100.2, 99.5, 99.0])
    pool = smc.Pool(DOWN, 100.0, known_at=0, equal=False)
    out = smc.sweeps(df, one(df), [pool], max_pen_atr=1.0)
    assert [(s.bar, s.level, s.extreme) for s in out] == [(1, 100.0, 99.5)]
    df2 = df.copy()
    df2.loc[df2.index[1], "close"] = 99.8            # closed below: broken, not swept, and the pool is gone
    assert smc.sweeps(df2, one(df2), [smc.Pool(DOWN, 100.0, 0, False)], 1.0) == []


def test_a_deep_wick_beyond_the_penetration_limit_is_not_a_sweep() -> None:
    df = bars([100.5, 100.5], highs=[101, 101], lows=[100.2, 98.5])
    assert smc.sweeps(df, one(df), [smc.Pool(DOWN, 100.0, 0, False)], max_pen_atr=1.0) == []


def test_a_pool_cannot_be_swept_on_the_bar_it_becomes_known() -> None:
    df = bars([100.5, 100.5, 100.5], highs=[101] * 3, lows=[100.2, 99.5, 100.2])
    assert smc.sweeps(df, one(df), [smc.Pool(DOWN, 100.0, known_at=1, equal=False)], 1.0) == []


def test_open_pools_skips_levels_already_traded_through() -> None:
    df = bars([100, 101, 102, 101], highs=[100.5, 104, 102.5, 101.5])
    pools = [smc.Pool(UP, 103.0, 0, False), smc.Pool(UP, 106.0, 0, False)]
    assert smc.open_pools(pools, 3, UP, 101.0, df) == [106.0]


# --- 8-9, 13. displacement, FVG, order blocks -------------------------------------------------------------------
def test_displacement_needs_a_big_body_relative_to_previous_atr_and_range() -> None:
    df = bars([100, 102], opens=[100, 100], highs=[100.2, 102.1], lows=[99.9, 99.9])
    d = smc.displacement(df, one(df), body_atr=1.0, body_ratio=0.6)
    assert d.tolist() == [0, UP]


def test_fvg_three_candle_rule_and_states() -> None:
    df = bars([100, 103, 104], highs=[100.5, 103.5, 105], lows=[99.5, 100.2, 101.5])
    z = smc.fair_value_gaps(df, one(df), min_gap_atr=0.2)
    assert len(z) == 1 and (z[0].side, z[0].bottom, z[0].top, z[0].created) == (UP, 100.5, 101.5, 2)
    g = z[0]
    g.update(high=103, low=101.0, close=102, t=3)
    assert g.state == "partial" and g.touched_at == 3
    g.update(high=102, low=100.4, close=101, t=4)
    assert g.state == "filled"
    g2 = smc.Zone("FVG", UP, 100.5, 101.5, 2, 1)
    g2.update(high=101, low=99.0, close=100.0, t=3)
    assert g2.state == "invalidated"


def test_zone_is_not_touched_on_its_own_creation_bar() -> None:
    z = smc.Zone("FVG", UP, 100.0, 101.0, created=5, source_bar=4)
    z.update(101, 99, 100.5, 5)
    assert z.state == "fresh" and z.touched_at is None


def test_order_block_is_last_opposite_candle_before_displacement_that_breaks_structure() -> None:
    o = [100, 101, 100.8, 100.4, 100.5, 104]
    c = [101, 100.8, 100.4, 100.6, 104, 104.5]
    df = bars(c, opens=o)
    disp = np.array([0, 0, 0, 0, UP, 0])
    event = np.array([0, 0, 0, 0, 0, 1])
    blocks = smc.order_blocks(df, disp, st(6, event=event), max_leg=10)
    assert len(blocks) == 1
    b = blocks[0]
    assert (b.side, b.source_bar, b.created) == (UP, 2, 5)  # bar 2 is the last down candle; known at the break
    assert smc.order_blocks(df, np.zeros(6, int), st(6, event=event)) == []   # no displacement, no OB


# --- 10. premium / discount -------------------------------------------------------------------------------------
def test_dealing_range_and_price_zones() -> None:
    high = np.array([110, 120, 115, 105, 100, 104], float)
    low = high - 2
    s = st(6, swing_high_bar=np.array([-1, -1, 1, 1, 1, 1]), swing_low_bar=np.array([-1, -1, -1, -1, 4, 4]))
    assert smc.dealing_range(s, 3, high, low) is None
    rng = smc.dealing_range(s, 5, high, low)
    assert rng == (98.0, 120.0)
    assert smc.zone_of(100, rng) == "discount" and smc.zone_of(118, rng) == "premium"
    assert smc.zone_of(109.5, rng) == "equilibrium" and smc.zone_of(130, rng) == "outside"
    assert smc.zone_of(100, None) == "none"


# --- 11. HTF bias and closed-candle alignment -------------------------------------------------------------------
def test_htf_bias_values() -> None:
    n = 40
    trend = np.ones(n, int)
    trend[:5] = 0
    event = np.zeros(n, int)
    event[5], event[20], event[22] = 1, -2, 2
    trend[20:22] = -1
    b = smc.htf_bias(st(n, trend=trend, event=event), min_bars=10, flip_window=12)
    assert b[3] == "uncertain" and b[8] == "uncertain"        # before min_bars
    assert b[15] == "bullish"
    assert b[21] == "bearish"                                  # the 5 -> 20 flip is too far apart to be a range
    assert b[25] == "ranging"                                  # CHoCH down then up within 12 candles
    assert b[38] == "bullish"                                  # 16 candles after the last flip: trend again
    assert set(b) <= set(smc.BIASES)


def test_align_closed_uses_only_closed_higher_timeframe_candles() -> None:
    h4 = pd.DataFrame(index=pd.date_range("2026-03-02 00:00", periods=3, freq="4h", tz="UTC"))
    vals = np.array(["bullish", "bearish", "ranging"], dtype=object)
    h1 = pd.date_range("2026-03-02 00:00", periods=9, freq="1h", tz="UTC")
    out = smc.align_closed(h4, vals, 4 * 3600, h1, 3600)
    # H1 bar 00:00 closes 01:00: no H4 candle closed yet. Bar 03:00 closes 04:00 = the first H4 close.
    assert list(out) == ["uncertain"] * 3 + ["bullish"] * 4 + ["bearish"] * 2


# --- 12. sessions and data quality ------------------------------------------------------------------------------
def test_sessions_by_utc_hour() -> None:
    ts = pd.Timestamp
    assert smc.session_of(ts("2026-03-02 03:00", tz="UTC")) == "asia"
    assert smc.session_of(ts("2026-03-02 08:00", tz="UTC")) == "london"
    assert smc.session_of(ts("2026-03-02 13:00", tz="UTC")) == "london_new_york"
    assert smc.session_of(ts("2026-03-02 18:00", tz="UTC")) == "new_york"
    idx = pd.DatetimeIndex([ts("2026-03-02 06:00", tz="UTC"), ts("2026-03-02 07:00", tz="UTC"),
                            ts("2026-03-02 21:00", tz="UTC")])
    assert smc.in_sessions(idx, ("london", "new_york")).tolist() == [False, True, False]


def test_missing_candles_are_gaps_but_the_weekend_and_daily_break_are_not() -> None:
    idx = pd.DatetimeIndex(["2026-03-05 10:00", "2026-03-05 11:00", "2026-03-05 13:00", "2026-03-05 16:00",
                            "2026-03-06 20:00", "2026-03-08 22:00"], tz="UTC")
    assert _gaps(idx, 3600).tolist() == [False, False, False, True, True, False]


# --- the whole strategy -----------------------------------------------------------------------------------------
RELAXED = SMCParams(require_discount=False, sessions=("asia", "london", "new_york"))


@pytest.fixture(scope="module")
def h1() -> pd.DataFrame:
    return synthetic_candles(3000, G.H1, seed=1)


def test_strategy_has_no_lookahead(h1: pd.DataFrame) -> None:
    def decide(d: pd.DataFrame) -> pd.DataFrame:
        return analyze(d, resample(d, G.H4), G.H1, G.H4, RELAXED, detail_for="none")[0]
    assert_no_lookahead(decide, h1, cuts=[1500, 2200, 2990])


def test_a_complete_setup_carries_every_output_field(h1: pd.DataFrame) -> None:
    dec, props = analyze(h1, resample(h1, G.H4), G.H1, G.H4, RELAXED)
    assert props, "expected at least one complete setup on this synthetic sample"
    for p in props:
        side = 1 if p.direction == "long" else -1
        assert p.reason_codes[-1] == "SETUP_COMPLETE" and p.advice_only
        assert side * (p.entry - p.stop_loss) > 0 and side * (p.take_profit - p.entry) > 0
        assert p.planned_rr >= RELAXED.min_rr - 1e-9
        assert p.liquidity_event and p.liquidity_event["bar_time"] < p.data_time
        assert p.order_block or p.fair_value_gap
        assert p.entry_zone and p.invalidation and p.confidence in ("low", "medium", "high")
        assert p.structure_state["htf_bias"] in ("bullish", "bearish")
        assert p.strategy == "smc_strict_v1" and p.version
    trades = dec[dec["decision"] != "NO_TRADE"]
    assert len(trades) == len(props)


def test_uncertain_bias_or_no_htf_means_no_trade(h1: pd.DataFrame) -> None:
    dec, props = analyze(h1, h1.iloc[0:0], G.H1, G.H4, RELAXED)
    assert props == [] and (dec["decision"] == "NO_TRADE").all()
    assert dec["reasons"].str.contains("BIAS_UNCERTAIN").any()


def test_latest_reports_not_enough_data() -> None:
    df = synthetic_candles(50, G.H1, seed=2)
    p = latest(df, resample(df, G.H4), G.H1, G.H4)
    assert p.decision == "NO_TRADE" and p.reason_codes[0].startswith("NOT_ENOUGH_DATA")


# --- comparison harness -----------------------------------------------------------------------------------------
def test_catalog_versions_match_the_registry() -> None:
    ids = [s.id for s in catalog.all_strategies()]
    assert ids == ["smc_strict_v1", "smc_balanced_v1", "ema_atr_benchmark_v1", "ema_trend", "vol_breakout",
                   "mean_reversion", "asia_range_breakout_v1", "trend_pullback_v1", "donchian_momentum_v1",
                   "regime_reversion_v1",
                   "donchian_momentum_v2"]
    assert all(s.info.get("known_weaknesses") for s in catalog.all_strategies())


def test_backtester_records_favourable_excursion(candles: pd.DataFrame) -> None:
    lim, ins = load_limits(ROOT / "config" / "risk.yaml"), load_instrument(ROOT / "config" / "instruments.yaml")
    r = run_backtest(candles, G.D, lim, ins)
    assert "mfe_r" in r.trades.columns and (r.trades["mfe_r"] >= 0).all()
    wins = r.trades[r.trades["r"] > 1]
    assert (wins["mfe_r"] >= 1).all()


def test_acceptance_rules_fail_closed() -> None:
    rules = {"min_trades": 30, "min_expectancy_r": 0.0, "min_profit_factor": 1.2, "max_drawdown_pct": 0.15,
             "worst_trade_r": -1.5, "max_top5_share": 0.6, "require_both_regimes": True}
    good = {"trades": 40, "expectancy_r": 0.3, "profit_factor": 1.5, "max_drawdown_pct": 0.05,
            "largest_loss_r": -1.1, "top5_share_of_profit": 0.4,
            "by_regime": {"trending": {"pnl": 10}, "non_trending": {"pnl": 5}}}
    assert accept(good, rules, True)["accepted"]
    assert not accept(good, rules, False)["accepted"]                     # look-ahead fails everything
    assert not accept({**good, "trades": 12}, rules, True)["accepted"]
    assert not accept({**good, "by_regime": {"trending": {"pnl": 10}}}, rules, True)["accepted"]
    assert not accept({"trades": 0}, rules, True)["accepted"]


def test_compare_reports_identical_assumptions_and_three_periods(tmp_path) -> None:  # type: ignore[no-untyped-def]
    df = synthetic_candles(2400, G.H1, seed=3)
    lim, ins = load_limits(ROOT / "config" / "risk.yaml"), load_instrument(ROOT / "config" / "instruments.yaml")
    specs = [s for s in catalog.all_strategies() if s.id in ("ema_trend", "vol_breakout")]
    rep = compare(df, G.H1, lim, ins, Costs(), specs=specs, walk_folds=2, source="synthetic")
    assert set(rep["periods"]) == {"training", "validation", "out_of_sample"}
    assert rep["periods"]["validation"][0] > rep["periods"]["training"][1]
    assert rep["periods"]["out_of_sample"][0] > rep["periods"]["validation"][1]
    assert rep["same_for_all"]["spread_usd"] == Costs().spread_usd
    for s in rep["strategies"]:
        assert {"training", "validation", "out_of_sample", "walk_forward", "acceptance", "chosen_settings"} <= set(s)
        assert s["lookahead_check"] == "passed"
        oos_start = pd.Timestamp(rep["periods"]["out_of_sample"][0])
        assert s["out_of_sample"].get("start") is None or pd.Timestamp(s["out_of_sample"]["start"]) >= oos_start
    assert rep["benchmark_buy_and_hold"]["out_of_sample"]
    paths = save_versions(rep, paper={"trades": 0}, folder=tmp_path)
    assert len(paths) == 2 and all(p.is_file() for p in paths)
    save_versions(rep, folder=tmp_path)
    import json
    doc = json.loads(paths[0].read_text())
    assert len(doc["runs"]) == 2 and doc["known_weaknesses"]


def test_buy_and_hold_benchmark_pays_costs() -> None:
    df = bars([100, 110], opens=[100, 105], freq="1D")
    out = buy_and_hold(df, df.index[0], df.index[-1], Costs(spread_usd=0.5, slippage_usd=0.1))
    assert out["one_ounce_pnl"] == pytest.approx(9.4) and out["price_return_pct"] == pytest.approx(0.1)


# --- intraday archive -------------------------------------------------------------------------------------------
def test_intraday_archive_runs_every_six_hours_and_survives_a_failing_timeframe(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from types import SimpleNamespace

    from app.workers import market_worker

    calls: list[str] = []

    def refresh(g: G, count: int) -> int:
        calls.append(g.value)
        if g is G.M5:
            raise RuntimeError("no 5-minute data")
        return 10

    c = SimpleNamespace(candles=SimpleNamespace(refresh=refresh))
    stamp = tmp_path / "s"
    out = market_worker.archive(c, now=1_000_000.0, stamp=stamp)  # type: ignore[arg-type]
    assert out["M5"] == {"error": "RuntimeError"} and out["M15"] == 10 and out["H4"] == 10
    assert market_worker.archive(c, now=1_000_000.0 + 3600, stamp=stamp) == {"skipped": "archived recently"}  # type: ignore[arg-type]
    market_worker.archive(c, now=1_000_000.0 + 7 * 3600, stamp=stamp)  # type: ignore[arg-type]
    assert calls.count("M15") == 2
    assert G.M5.seconds == 300


def test_yahoo_still_forming_quote_row_is_never_a_candle() -> None:
    from app.market_data.yahoo_adapter import parse_chart
    ts = [pd.Timestamp(x, tz="UTC").value // 10**9 for x in ("2026-12-07 02:00", "2026-12-07 03:00",
                                                            "2026-12-07 04:34:07")]
    payload = {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [
        {"open": [1, 2, 3], "high": [2, 3, 4], "low": [0.5, 1.5, 2.5], "close": [1.5, 2.5, 3.5],
         "volume": [0, 0, 0]}]}}]}}
    df = parse_chart(payload, G.H1, now=pd.Timestamp("2026-12-07 06:00", tz="UTC").to_pydatetime())
    assert list(df.index.strftime("%H:%M")) == ["02:00", "03:00"]
    m5 = parse_chart(payload, G.M5, now=pd.Timestamp("2026-12-07 06:00", tz="UTC").to_pydatetime())
    assert "04:34" not in list(m5.index.strftime("%H:%M"))


def test_newest_hours_come_from_a_short_request_when_the_long_one_leaves_them_blank() -> None:
    import httpx

    from app.market_data.yahoo_adapter import YahooGold
    hours = pd.date_range(pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=9), periods=8, freq="1h")
    ts = [t.value // 10**9 for t in hours]

    def payload(blank_last: int) -> dict:
        c = [3800.0 + i for i in range(8)]
        q = {k: list(c) for k in ("open", "high", "low", "close")}
        q["volume"] = [1.0] * 8
        for k in q:
            for i in range(8 - blank_last, 8):
                q[k][i] = None
        return {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [q]}}]}}

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload(0 if req.url.params.get("range") == "5d" else 2))

    y = YahooGold("GC=F", 0.35, client=httpx.Client(transport=httpx.MockTransport(handler)))
    df = y.candles(G.H1, 500)
    assert df.index[-1] == hours[-1] and len(df) == 8


def test_a_failing_short_request_keeps_the_long_answer() -> None:
    import httpx

    from app.market_data.yahoo_adapter import YahooGold
    hours = pd.date_range(pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=6), periods=5, freq="1h")
    body = {"chart": {"result": [{"timestamp": [t.value // 10**9 for t in hours], "indicators": {"quote": [
        {k: [3800.0] * 5 for k in ("open", "high", "low", "close")} | {"volume": [0.0] * 5}]}}]}}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.params.get("range") == "5d":
            return httpx.Response(500)
        return httpx.Response(200, json=body)

    y = YahooGold("GC=F", 0.35, client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert len(y.candles(G.H1, 500)) == 5
    assert len(y.candles(G.H4, 500)) >= 1
