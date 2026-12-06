"""Backtest gold_breakout_v1 on stored or downloaded candles, with costs, a stress test and walk-forward.

    python scripts/run_backtest.py --granularity D --source yahoo
    python scripts/run_backtest.py --granularity H4 --source db --pipeline     # the full agent pipeline (slower)

Results describe the past only. A backtest that passes is a reason to paper trade, not to expect profit.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from app.backtesting.anti_leakage import assert_fills_after_signals
from app.backtesting.engine import Costs, run_backtest
from app.backtesting.metrics import as_jsonable, verdict
from app.backtesting.walk_forward import walk_forward
from app.container import build
from app.domain.enums import Granularity
from app.logging_config import configure_logging
from app.settings import Settings
from app.storage.database import session_scope
from app.storage.repositories import BacktestRepository
from app.strategy.gold_breakout import NAME, BreakoutParams


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--granularity", default="D", choices=[g.value for g in Granularity])
    ap.add_argument("--source", default="provider", choices=["provider", "db"],
                    help="provider = download now (MARKET_DATA_SOURCE); db = candles already stored")
    ap.add_argument("--bars", type=int, default=5000)
    ap.add_argument("--pipeline", action="store_true", help="decide with every agent, not just the strategy")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    s = Settings()
    configure_logging(s.log_level, s.log_json)
    c = build(s, create_tables=True)
    g = Granularity(a.granularity)
    df = c.provider.candles(g, a.bars) if a.source == "provider" else c.candles.load(g, a.bars)
    if len(df) < 300:
        raise SystemExit(f"only {len(df)} {g.value} candles: not enough to test (need 300+)")
    p = BreakoutParams()
    r = run_backtest(df, g, c.limits, c.instrument, p, Costs(), s.paper_starting_balance,
                     mode="pipeline" if a.pipeline else "strategy")
    assert_fills_after_signals(r.trades)
    stress = run_backtest(df, g, c.limits, c.instrument, p, Costs().scaled(2.0), s.paper_starting_balance)
    _, _, wf = walk_forward(df, g, c.limits, c.instrument, train_bars=max(300, len(df) // 4),
                            test_bars=max(100, len(df) // 8))
    word, why = verdict(r.metrics)
    report = {"strategy": NAME, "granularity": g.value, "candles": len(df),
              "from": df.index[0].isoformat(), "to": df.index[-1].isoformat(),
              "verdict": word, "why": why, "metrics": as_jsonable(r.metrics),
              "double_costs": as_jsonable(stress.metrics), "walk_forward": as_jsonable(wf),
              "note": "Past results only. No result here promises future profit."}
    if not a.no_save:
        with session_scope(c.sessions) as ses:
            report["run_id"] = BacktestRepository(ses).save(
                g, NAME, p.model_dump(), {**as_jsonable(r.metrics), "verdict": word},
                df.index[0].to_pydatetime(), df.index[-1].to_pydatetime())
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
