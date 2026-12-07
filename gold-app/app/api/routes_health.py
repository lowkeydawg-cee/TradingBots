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
            "news_blackout": window.name if window else None,
            "data_quality": _dq(c), "worker": _worker(c)}


def _dq(c: Container) -> dict[str, Any]:
    from app.api.routes_measure import data_quality_for
    try:
        q = data_quality_for(c)
    except Exception as exc:  # health must answer even when a check breaks
        return {"status": "UNKNOWN", "error": type(exc).__name__}
    return {k: q[k] for k in ("status", "source", "secondary", "single_source", "paper_execution_allowed", "message",
                              "age_open_hours", "missing_candles", "problems")}


def _worker(c: Container) -> dict[str, Any]:
    from app.api.routes_measure import worker_view
    try:
        w = worker_view(c)
    except Exception as exc:
        return {"status": "UNKNOWN", "error": type(exc).__name__}
    st = w.get("state") or {}
    return {"status": st.get("status", "NEVER_STARTED"), "last_pass_at": st.get("last_pass_at"),
            "last_processed_candle": st.get("last_processed_candle"), "heartbeat_age_s": w.get("heartbeat_age_s")}
