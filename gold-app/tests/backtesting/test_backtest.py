"""The backtester must not see the future, must fill after the signal, and must charge costs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.backtesting.anti_leakage import LeakageError, assert_fills_after_signals, assert_no_lookahead
from app.backtesting.engine import Costs, decisions_strategy, run_backtest
from app.backtesting.metrics import compute, losing_streak, max_drawdown, verdict
from app.backtesting.walk_forward import walk_forward
from app.domain.enums import Granularity
from app.risk.limits import load_instrument, load_limits
from app.settings import ROOT
from app.strategy.gold_breakout import BreakoutParams

L = load_limits(ROOT / "config" / "risk.yaml")
I = load_instrument(ROOT / "config" / "instruments.yaml")  # noqa: E741
P = BreakoutParams()


def test_strategy_decisions_have_no_lookahead(candles: pd.DataFrame) -> None:
    assert_no_lookahead(lambda d: decisions_strategy(d, P), candles, cuts=[400, 650, 900, 1100])


def test_lookahead_detector_catches_a_cheat(candles: pd.DataFrame) -> None:
    def cheat(d: pd.DataFrame) -> pd.DataFrame:
        out = decisions_strategy(d, P).copy()
        future = d["close"].shift(-1) > d["close"]
        out["decision"] = np.where(future, "BUY", "NO_TRADE")
        return out
    with pytest.raises(LeakageError):
        assert_no_lookahead(cheat, candles, cuts=[400, 800])


def test_fills_come_after_signals(candles: pd.DataFrame) -> None:
    r = run_backtest(candles, Granularity.D, L, I, P)
    assert len(r.trades) > 5
    assert_fills_after_signals(r.trades)
    assert (r.trades["entry_time"] > r.trades["signal_time"]).all()
    assert (r.trades["exit_time"] >= r.trades["entry_time"]).all()


def test_costs_reduce_profit_per_ounce(candles: pd.DataFrame) -> None:
    # sizing includes the spread, so position sizes differ; compare the result per ounce, trade by trade
    def per_oz(c: Costs) -> pd.Series:
        t = run_backtest(candles, Granularity.D, L, I, P, c).trades
        return (t["pnl"] / t["units"]).set_axis(t["signal_time"])
    free, paid, double = per_oz(Costs(0, 0)), per_oz(Costs()), per_oz(Costs().scaled(2))
    common = free.index.intersection(paid.index).intersection(double.index)
    assert len(common) > 5
    assert (free[common] > paid[common]).all() and (paid[common] > double[common]).all()


def test_losses_are_bounded_by_the_risk_budget(candles: pd.DataFrame) -> None:
    r = run_backtest(candles, Granularity.D, L, I, P)
    stops = r.trades[r.trades["exit_reason"] == "STOP"]
    # gaps can push a stop past its level, but a normal stop loses about the risk budget, not more
    assert (stops["pnl"] >= -L.risk_per_trade_usd * 3).all()


def test_pipeline_mode_uses_every_agent(candles: pd.DataFrame) -> None:
    r = run_backtest(candles.iloc[-500:], Granularity.D, L, I, P, mode="pipeline")
    assert len(r.decisions) == 500
    assert set(r.decisions["decision"]) <= {"BUY", "SELL", "NO_TRADE"}


def test_metrics_and_verdict() -> None:
    eq = pd.Series([100.0, 120, 90, 130, 80])
    dd_usd, dd_pct = max_drawdown(eq)
    assert dd_usd == pytest.approx(50) and dd_pct == pytest.approx(50 / 130)
    assert losing_streak(pd.Series([1, -1, -2, -3, 4, -1])) == 3
    assert verdict({"trades": 5, "total_pnl": 900})[0] == "NOT ENOUGH TRADES"
    assert verdict({"trades": 50, "total_pnl": -10})[0] == "LOSES"
    assert verdict({"trades": 50, "total_pnl": 10, "first_half_pnl": 20, "second_half_pnl": -10})[0] == "MIXED"
    assert verdict({"trades": 50, "total_pnl": 10, "first_half_pnl": 5, "second_half_pnl": 5})[0] == "PASSES"


def test_metrics_on_no_trades() -> None:
    m = compute(pd.DataFrame(), pd.Series([10_000.0]), 10_000.0)
    assert m["trades"] == 0


def test_walk_forward_only_counts_out_of_sample(candles: pd.DataFrame) -> None:
    folds, trades, m = walk_forward(candles, Granularity.D, L, I, train_bars=300, test_bars=150)
    assert folds
    if not trades.empty:
        first_test = folds[0].test_start
        assert (trades["signal_time"] >= first_test).all()
