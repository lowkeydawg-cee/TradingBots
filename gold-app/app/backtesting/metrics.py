"""Backtest statistics. Reported as measured; nothing here is a forecast."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def max_drawdown(equity: pd.Series) -> tuple[float, float]:
    """(worst fall in dollars, as a fraction of the high point before it)."""
    if equity.empty:
        return 0.0, 0.0
    peak = equity.cummax()
    dd = peak - equity
    i = int(dd.to_numpy().argmax())
    return float(dd.iloc[i]), float(dd.iloc[i] / peak.iloc[i]) if peak.iloc[i] > 0 else 0.0


def losing_streak(pnl: pd.Series) -> int:
    best = run = 0
    for x in pnl:
        run = run + 1 if x <= 0 else 0
        best = max(best, run)
    return best


def compute(trades: pd.DataFrame, equity: pd.Series, starting_balance: float) -> dict[str, float | int | str | None]:
    n = len(trades)
    pnl = trades["pnl"] if n else pd.Series(dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    dd_usd, dd_pct = max_drawdown(equity)
    daily = (equity.resample("1D").last().dropna()
             if len(equity) and isinstance(equity.index, pd.DatetimeIndex) else equity)
    rets = daily.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * math.sqrt(252)) if len(rets) > 10 and rets.std() > 0 else None
    half = n // 2
    return {
        "trades": n,
        "win_rate": round(float(len(wins) / n), 4) if n else None,
        "total_pnl": round(float(pnl.sum()), 2),
        "return_pct": round(float(pnl.sum() / starting_balance), 4),
        "avg_r": round(float(trades["r"].mean()), 3) if n else None,
        "expectancy_usd": round(float(pnl.mean()), 2) if n else None,
        "profit_factor": (round(float(wins.sum() / -losses.sum()), 3) if n and losses.sum() < 0
                          else (None if not n else math.inf if len(wins) else 0.0)),
        "avg_win": round(float(wins.mean()), 2) if len(wins) else None,
        "avg_loss": round(float(losses.mean()), 2) if len(losses) else None,
        "max_drawdown_usd": round(dd_usd, 2),
        "max_drawdown_pct": round(dd_pct, 4),
        "sharpe_daily": round(sharpe, 3) if sharpe is not None else None,
        "losing_streak": losing_streak(pnl),
        "avg_bars_held": round(float(trades["bars"].mean()), 1) if n else None,
        "first_half_pnl": round(float(pnl.iloc[:half].sum()), 2) if n else 0.0,
        "second_half_pnl": round(float(pnl.iloc[half:].sum()), 2) if n else 0.0,
        "exits": ", ".join(f"{k} {v}" for k, v in trades["exit_reason"].value_counts().items()) if n else "",
        "start": str(equity.index[0]) if len(equity) else None,
        "end": str(equity.index[-1]) if len(equity) else None,
    }


def verdict(m: dict[str, float | int | str | None], min_trades: int = 30) -> tuple[str, str]:
    """A plain verdict with the rule written down before the result: enough trades, profit after costs, and
    profit in both halves. It describes the past only."""
    n = int(m.get("trades") or 0)
    pnl = float(m.get("total_pnl") or 0)
    if n < min_trades:
        return "NOT ENOUGH TRADES", f"{n} trades; at least {min_trades} are needed to judge"
    if pnl <= 0:
        return "LOSES", f"${pnl:,.0f} after costs over {n} trades"
    if float(m.get("first_half_pnl") or 0) <= 0 or float(m.get("second_half_pnl") or 0) <= 0:
        return "MIXED", "made money overall but lost in one half of the period"
    return "PASSES", f"+${pnl:,.0f} after costs over {n} trades, profitable in both halves"


def as_jsonable(m: dict[str, Any]) -> dict[str, Any]:
    """JSON-safe copy: NaN and infinity become None, numpy numbers become Python numbers, nested dicts and lists
    are cleaned too."""
    def clean(v: Any) -> Any:
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float) and (np.isinf(v) or np.isnan(v)):
            return None
        return v
    return {k: clean(v) for k, v in m.items()}
