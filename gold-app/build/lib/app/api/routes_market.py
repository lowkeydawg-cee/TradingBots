from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import container
from app.container import Container
from app.workers import market_worker
from app.workers.signal_worker import get_quote

router = APIRouter(prefix="/market", tags=["market"])


@router.get("/candles")
def candles(limit: int = Query(200, ge=1, le=5000), c: Container = Depends(container)) -> list[dict[str, Any]]:
    df = c.candles.load(c.settings.granularity, limit=limit)
    return [{"time": t.isoformat(), **{k: float(v) for k, v in row.items()}} for t, row in df.iterrows()]


@router.get("/quote")
def quote(c: Container = Depends(container)) -> dict[str, Any]:
    q, assumed = get_quote(c)
    if q is None:
        raise HTTPException(503, "no price available")
    return {**q.model_dump(mode="json"), "spread": round(q.spread, 3), "spread_is_assumed": assumed}


@router.post("/refresh")
def refresh(c: Container = Depends(container)) -> dict[str, Any]:
    return market_worker.run_once(c)
