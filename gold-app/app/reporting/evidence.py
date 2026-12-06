"""The finish line (config/evidence.yaml): what has to be true before we call the gold strategy proven."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from sqlalchemy.orm import Session, sessionmaker

from app.settings import ROOT
from app.storage.database import session_scope
from app.storage.repositories import BacktestRepository, PositionRepository

CONFIG = ROOT / "config" / "evidence.yaml"


def finish_line(sessions: sessionmaker[Session], path: Path = CONFIG) -> dict[str, Any]:
    rules = yaml.safe_load(path.read_text()) or {}
    with session_scope(sessions) as s:
        closed = PositionRepository(s).closed()
        runs = BacktestRepository(s).latest(50)
        bt = next((r for r in runs if r.strategy != "robustness" and r.granularity == "D"), None)
        rb = next((r for r in runs if r.strategy == "robustness"), None)
        bt_metrics = dict(bt.metrics) if bt else {}
        rb_metrics = dict(rb.metrics) if rb else {}
    n, need_n = len(closed), int(rules.get("min_paper_trades", 30))
    pnl = round(sum(p.realized_pnl for p in closed), 2)
    wins = sum(1 for p in closed if p.realized_pnl > 0)
    paper_wr = wins / n if n else None
    bt_wr = bt_metrics.get("win_rate")
    checks = [
        {"name": "Daily backtest verdict", "need": rules.get("backtest_verdict", "PASSES"),
         "have": bt_metrics.get("verdict", "not run"),
         "ok": bt_metrics.get("verdict") == rules.get("backtest_verdict", "PASSES")},
        {"name": "Robustness check", "need": rules.get("robustness_verdict", "STURDY"),
         "have": rb_metrics.get("verdict", "not run"),
         "ok": rb_metrics.get("verdict") == rules.get("robustness_verdict", "STURDY")},
        {"name": "Closed demo trades", "need": f"{need_n}+", "have": str(n), "ok": n >= need_n,
         "progress": min(1.0, n / need_n)},
        {"name": "Demo profit after costs", "need": f"above ${rules.get('min_paper_pnl_usd', 0):,.0f}",
         "have": f"${pnl:+,.2f}", "ok": n > 0 and pnl > float(rules.get("min_paper_pnl_usd", 0))},
        {"name": "Demo win rate vs backtest", "need": f"within {rules.get('max_win_rate_gap', 0.15):.0%} below",
         "have": (f"{paper_wr:.0%} vs {bt_wr:.0%}" if paper_wr is not None and bt_wr is not None
                  else "not enough data"),
         "ok": paper_wr is not None and bt_wr is not None
         and paper_wr >= float(bt_wr) - float(rules.get("max_win_rate_gap", 0.15))},
    ]
    done = sum(c["ok"] for c in checks)
    return {"checks": checks, "done": done, "total": len(checks), "proven": done == len(checks),
            "note": "Even when every line is met, this is evidence about the past, not a promise."}
