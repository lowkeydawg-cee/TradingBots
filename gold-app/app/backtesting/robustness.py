"""Is the result a fluke? Three checks on the same candles, all after costs:

1. Neighbours: the strategy with nearby settings (channel, stop, target). A real edge survives small changes;
   a lucky setting is surrounded by losers.
2. Year by year: how many calendar years made money.
3. Luck test (bootstrap): resample the trades 2,000 times; the share of samples that lose money is roughly the
   chance a strategy with no real edge would have produced a result this good.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from app.backtesting.engine import Costs, run_backtest
from app.domain.enums import Granularity
from app.risk.limits import Instrument, RiskLimits
from app.strategy.gold_breakout import BreakoutParams

CHANNELS = (15, 20, 25, 30)
STOPS = (1.5, 2.0, 2.5, 3.0)
TARGETS = (1.5, 2.0, 2.5)


def neighbours(df: pd.DataFrame, g: Granularity, limits: RiskLimits, instrument: Instrument,
               base: BreakoutParams = BreakoutParams(), costs: Costs = Costs()) -> list[dict[str, Any]]:
    rows = []
    for ch, st, rr in itertools.product(CHANNELS, STOPS, TARGETS):
        p = base.model_copy(update={"channel": ch, "stop_atr": st, "reward_risk": rr})
        m = run_backtest(df, g, limits, instrument, p, costs).metrics
        rows.append({"channel": ch, "stop_atr": st, "reward_risk": rr, "trades": m["trades"],
                     "total_pnl": m["total_pnl"], "win_rate": m["win_rate"],
                     "is_default": (ch, st, rr) == (base.channel, base.stop_atr, base.reward_risk)})
    return rows


def by_year(trades: pd.DataFrame) -> list[dict[str, Any]]:
    if trades.empty:
        return []
    t = trades.assign(year=pd.to_datetime(trades["exit_time"]).dt.year)
    return [{"year": int(y), "trades": int(len(g)), "pnl": round(float(g["pnl"].sum()), 2)}
            for y, g in t.groupby("year")]


def luck_test(pnl: pd.Series, samples: int = 2000, seed: int = 1) -> float | None:
    """Share of bootstrap samples (trades drawn with replacement) whose total is zero or negative."""
    x = pnl.to_numpy(dtype=float)
    if len(x) < 5:
        return None
    rng = np.random.default_rng(seed)
    totals = rng.choice(x, size=(samples, len(x)), replace=True).sum(axis=1)
    return round(float((totals <= 0).mean()), 3)


def report(df: pd.DataFrame, g: Granularity, limits: RiskLimits, instrument: Instrument,
           base: BreakoutParams = BreakoutParams()) -> dict[str, Any]:
    grid = neighbours(df, g, limits, instrument, base)
    pnl = [r["total_pnl"] for r in grid]
    main = run_backtest(df, g, limits, instrument, base)
    years = by_year(main.trades)
    luck = luck_test(main.trades["pnl"]) if not main.trades.empty else None
    share = sum(p > 0 for p in pnl) / len(pnl)
    if share >= 0.7 and (luck is not None and luck <= 0.1):
        word = "STURDY"
        why = f"{share:.0%} of nearby settings make money and only {luck:.0%} of luck samples lose"
    elif share >= 0.5:
        word = "SHAKY"
        why = f"{share:.0%} of nearby settings make money; luck test {luck if luck is not None else 'n/a'}"
    else:
        word = "FRAGILE"
        why = f"only {share:.0%} of nearby settings make money: the default may just be a lucky setting"
    return {"verdict": word, "why": why, "share_profitable": round(share, 3),
            "median_pnl": round(float(np.median(pnl)), 2), "worst_pnl": min(pnl), "best_pnl": max(pnl),
            "luck_loss_share": luck, "years": years,
            "years_profitable": sum(1 for y in years if y["pnl"] > 0), "grid": grid,
            "trades": main.metrics["trades"], "total_pnl": main.metrics["total_pnl"],
            "note": "Describes the past only."}
