"""Walk-forward test: choose settings on a past window, then judge them only on the window that follows.

The candidate list is small and fixed in advance (CANDIDATES), which limits how much the test can be fitted to
noise. Only the out-of-sample (test) windows count in the final numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.backtesting.engine import BacktestResult, Costs, run_backtest
from app.backtesting.metrics import compute
from app.domain.enums import Granularity
from app.risk.limits import Instrument, RiskLimits
from app.strategy.gold_breakout import BreakoutParams

CANDIDATES = [BreakoutParams(channel=c, stop_atr=s) for c in (20, 40) for s in (1.5, 2.5)]


@dataclass
class Fold:
    train_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    chosen: BreakoutParams
    train_metrics: dict
    test_metrics: dict


def _score(r: BacktestResult, min_trades: int) -> float:
    m = r.metrics
    if int(m["trades"] or 0) < min_trades:
        return float("-inf")
    return float(m["expectancy_usd"] or 0)


def walk_forward(df: pd.DataFrame, granularity: Granularity, limits: RiskLimits, instrument: Instrument,
                 train_bars: int, test_bars: int, costs: Costs = Costs(),
                 candidates: list[BreakoutParams] | None = None, min_train_trades: int = 10
                 ) -> tuple[list[Fold], pd.DataFrame, dict]:
    candidates = candidates or CANDIDATES
    warm = max(p.warmup for p in candidates)
    folds: list[Fold] = []
    oos: list[pd.DataFrame] = []
    start = warm
    while start + train_bars + test_bars <= len(df):
        train_end, test_end = start + train_bars, start + train_bars + test_bars
        train = df.iloc[start - warm:train_end]
        results = {p: run_backtest(train, granularity, limits, instrument, p, costs) for p in candidates}
        # only trades that open inside the training window count for choosing
        best = max(candidates, key=lambda p: _score(_inside(results[p], df.index[start]), min_train_trades))
        test = df.iloc[train_end - warm:test_end]            # warm-up history only; trades counted from train_end
        r = _inside(run_backtest(test, granularity, limits, instrument, best, costs), df.index[train_end])
        folds.append(Fold(df.index[start], df.index[train_end], df.index[test_end - 1], best,
                          _inside(results[best], df.index[start]).metrics, r.metrics))
        oos.append(r.trades)
        start += test_bars
    trades = pd.concat(oos, ignore_index=True) if oos else pd.DataFrame()
    if trades.empty:
        return folds, trades, {"trades": 0}
    eq = 10_000 + trades.set_index("exit_time")["pnl"].cumsum()
    return folds, trades, compute(trades, eq.sort_index(), 10_000.0)


def _inside(r: BacktestResult, start: pd.Timestamp) -> BacktestResult:
    t = r.trades[r.trades["signal_time"] >= start] if not r.trades.empty else r.trades
    eq = r.equity[r.equity.index >= start]
    eq = eq - (eq.iloc[0] - 10_000.0) if len(eq) else eq
    return BacktestResult(t.reset_index(drop=True), eq, compute(t.reset_index(drop=True), eq, 10_000.0))
