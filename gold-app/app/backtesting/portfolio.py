"""Combined book of several frozen rules (Saint's idea 8, 2026-12-13): does a second rule smooth the first?

Each rule is run exactly as the experiment runs it (same decisions, news rule, central costs, next-open fills), on
the same period, then the trades are put together with equal risk per trade (1R each). Reported per rule and for the
book: trades, average R, total R, maximum drawdown in R, longest losing streak, share of profitable months, and the
correlation of the rules' monthly results. Nothing here trades or changes a rule.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from app.backtesting import costs_model, experiment
from app.backtesting.aggregation import aggregate
from app.domain.enums import Granularity
from app.risk.limits import Instrument, RiskLimits
from app.risk.news_blackout import NewsBlackout
from app.strategy import catalog


def rule_trades(sid: str, base: pd.DataFrame, g: Granularity, cfg: dict[str, Any], limits: RiskLimits,
                instrument: Instrument, blackout: NewsBlackout | None, start: pd.Timestamp | None,
                end: pd.Timestamp | None, now: datetime, base_g: Granularity = Granularity.M5) -> pd.DataFrame:
    spec = catalog.get(sid)
    df = aggregate(base, g, now, base_g).candles
    dec = experiment.decide(spec, df, g, None, None, blackout)
    fast = g.value in cfg["sensitive_timeframes"]
    sc = costs_model.scenario(cfg, "central", fast)
    cs = costs_model.costs_for(experiment.costs_from(cfg), sc)
    sp = costs_model.spread_by_bar(pd.DatetimeIndex(df.index), cs.spread_usd,
                                   cfg.get("spread_widening") if sc.get("widening") else None, blackout)
    r = experiment._period(df, dec, g, spec.params, limits, instrument, cs, float(cfg["starting_balance"]), start,
                           end, sp, int(sc.get("entry_delay_bars", 0)))
    t = r.trades
    return t[t["exit_reason"] != "END_OF_TEST"] if len(t) else t


def _stats(t: pd.DataFrame) -> dict[str, Any]:
    if not len(t):
        return {"trades": 0}
    t = t.sort_values("exit_time")
    r = t["r"].astype(float).to_numpy()
    curve = np.cumsum(r)
    dd = float(np.max(np.maximum.accumulate(np.r_[0.0, curve])[1:] - curve)) if len(curve) else 0.0
    streak = best = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)
    months = pd.Series(r, index=pd.to_datetime(t["exit_time"], utc=True).dt.strftime("%Y-%m")).groupby(level=0).sum()
    return {"trades": len(r), "avg_r": round(float(r.mean()), 3), "total_r": round(float(r.sum()), 2),
            "max_drawdown_r": round(dd, 2), "longest_losing_streak": best,
            "profitable_months_pct": round(float((months > 0).mean()), 3), "months": len(months),
            "return_to_drawdown": round(float(r.sum()) / dd, 2) if dd > 0 else None}


def monthly_r(t: pd.DataFrame) -> pd.Series:
    if not len(t):
        return pd.Series(dtype=float)
    return pd.Series(t["r"].astype(float).to_numpy(),
                     index=pd.to_datetime(t["exit_time"], utc=True).dt.strftime("%Y-%m")).groupby(level=0).sum()


def combine(books: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Each rule alone, the book (all trades together, 1R each), and the correlation of monthly R between rules."""
    out: dict[str, Any] = {"rules": {k: _stats(v) for k, v in books.items()}}
    frames = [v.assign(rule=k) for k, v in books.items() if len(v)]
    out["book"] = _stats(pd.concat(frames)) if frames else {"trades": 0}
    m = pd.DataFrame({k: monthly_r(v) for k, v in books.items()}).fillna(0.0)
    names = list(books)
    if len(names) == 2 and len(m) >= 6 and m[names[0]].std() > 0 and m[names[1]].std() > 0:
        out["monthly_correlation"] = round(float(m[names[0]].corr(m[names[1]])), 3)
    else:
        out["monthly_correlation"] = None
    out["note"] = ("Equal risk per trade (1R each). The second rule earns its place only if it is positive on its "
                   "own AND the book's drawdown or losing streak improves on the first rule alone.")
    return out
