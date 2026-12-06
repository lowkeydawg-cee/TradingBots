from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import container
from app.container import Container
from app.domain.errors import SafetyError
from app.reporting.trade_journal import orders, positions
from app.workers import monitoring_worker

router = APIRouter(prefix="/trades", tags=["trades"])


@router.get("/orders")
def list_orders(n: int = Query(50, ge=1, le=500), c: Container = Depends(container)) -> list[dict[str, Any]]:
    return orders(c.sessions, n)


@router.get("/positions")
def list_positions(n: int = Query(100, ge=1, le=1000), c: Container = Depends(container)) -> list[dict[str, Any]]:
    return positions(c.sessions, n)


@router.post("/monitor")
def monitor(c: Container = Depends(container)) -> dict[str, Any]:
    return monitoring_worker.run_once(c)


@router.post("/flatten-paper")
def flatten_paper(confirm: bool = Query(False), c: Container = Depends(container)) -> dict[str, Any]:
    """Emergency: closes every open DEMO position. Needs ?confirm=true. No live equivalent exists."""
    if not confirm:
        raise HTTPException(400, "add ?confirm=true to close every demo position")
    try:
        return monitoring_worker.flatten_paper(c, "API request")
    except SafetyError as exc:
        raise HTTPException(409, str(exc)) from exc
