"""Health: mode, safety switches and data freshness. Never shows a secret."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends

from app.api.deps import container
from app.container import Container
from app.market_data.data_quality import check

router = APIRouter(tags=["health"])


@router.get("/health")
def health(c: Container = Depends(container)) -> dict[str, Any]:
    g = c.settings.granularity
    df = c.candles.load(g, limit=c.signals.params.warmup)
    q = check(df, g, max_age_bars=c.limits.max_candle_age_bars)
    now = datetime.now(UTC)
    window = c.blackout.active(now)
    last_close = q.last_close or (df.index[-1] + timedelta(seconds=g.seconds)).to_pydatetime() if len(df) else None
    return {"status": "ok", "time": now.isoformat(), "settings": c.settings.safe_summary(),
            "live_trading": "disabled in Version 1",
            "data": {"candles": len(df), "last_close": last_close.isoformat() if last_close else None,
                     "quality_ok": q.ok, "problems": q.problems},
            "news_blackout": window.name if window else None}
