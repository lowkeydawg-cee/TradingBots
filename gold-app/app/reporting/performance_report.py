"""Paper performance from closed demo positions, next to the latest backtest, so live drift is visible."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy.orm import Session, sessionmaker

from app.backtesting.metrics import as_jsonable, compute
from app.storage.database import session_scope
from app.storage.repositories import BacktestRepository, PositionRepository


def paper_performance(sessions: sessionmaker[Session], starting_balance: float) -> dict[str, Any]:
    with session_scope(sessions) as s:
        closed = PositionRepository(s).closed()
        unrealized = PositionRepository(s).unrealized()
        runs = BacktestRepository(s).latest(1)
        backtest: dict[str, Any] | None = (
            {"granularity": runs[0].granularity, "strategy": runs[0].strategy, "metrics": runs[0].metrics,
             "created_at": runs[0].created_at.isoformat()} if runs else None)
    if closed:
        trades = pd.DataFrame([{"pnl": p.realized_pnl, "r": 0.0, "bars": 0,
                                "exit_reason": p.exit_reason.value if p.exit_reason else ""} for p in closed])
        times = pd.DatetimeIndex([pd.Timestamp(p.closed_at) for p in closed])
        eq = pd.Series(starting_balance + trades["pnl"].cumsum().to_numpy(), index=times)
        m = as_jsonable(compute(trades, eq, starting_balance))
        m.pop("avg_r", None)
        m.pop("avg_bars_held", None)
    else:
        m = {"trades": 0}
    drift = None
    if backtest and closed and len(closed) >= 20 and backtest["metrics"].get("win_rate") is not None:
        live_wr, test_wr = m.get("win_rate") or 0.0, backtest["metrics"]["win_rate"]
        if live_wr < test_wr - 0.15:
            drift = f"paper wins {live_wr:.0%} against {test_wr:.0%} in the backtest: the pattern may have changed"
    return {"paper": m, "unrealized_pnl": round(unrealized, 2), "latest_backtest": backtest, "drift": drift,
            "note": "Demo money. Past and paper results do not promise future results."}
