from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from app.api.deps import container
from app.container import Container
from app.reporting.trade_journal import journal
from app.workers import signal_worker

router = APIRouter(prefix="/signals", tags=["signals"])


@router.get("")
def latest(n: int = Query(50, ge=1, le=500), c: Container = Depends(container)) -> list[dict[str, Any]]:
    """The journal: every decision, NO_TRADE included, with reasons and the risk engine's verdict."""
    return journal(c.sessions, n)


@router.post("/run")
def run(c: Container = Depends(container)) -> dict[str, Any]:
    """Analyzes the newest closed candle now. In research mode this only records a proposal; in paper mode an
    approved proposal becomes a demo order. There is no other way to place an order through the API."""
    return signal_worker.run_once(c)
