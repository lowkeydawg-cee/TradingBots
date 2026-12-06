from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from app.api.deps import container
from app.container import Container
from app.reporting.performance_report import paper_performance
from app.reporting.trade_journal import safety_events
from app.storage.database import session_scope
from app.storage.repositories import BacktestRepository

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("/performance")
def performance(c: Container = Depends(container)) -> dict[str, Any]:
    return paper_performance(c.sessions, c.settings.paper_starting_balance)


@router.get("/safety")
def safety(n: int = Query(50, ge=1, le=500), c: Container = Depends(container)) -> list[dict[str, Any]]:
    return safety_events(c.sessions, n)


@router.get("/backtests")
def backtests(c: Container = Depends(container)) -> list[dict[str, Any]]:
    with session_scope(c.sessions) as s:
        return [{"id": r.id, "created_at": r.created_at.isoformat(), "granularity": r.granularity,
                 "strategy": r.strategy, "params": r.params, "metrics": r.metrics}
                for r in BacktestRepository(s).latest()]
