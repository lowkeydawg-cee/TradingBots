"""Market worker: keeps the newest closed gold candles in the database."""

from __future__ import annotations

from typing import Any

from app.container import Container
from app.domain.enums import Granularity
from app.logging_config import get_logger

log = get_logger("market_worker")


def run_once(c: Container, granularity: Granularity | None = None, count: int = 500) -> dict[str, Any]:
    g = granularity or c.settings.granularity
    try:
        n = c.candles.refresh(g, count)
    except Exception as exc:  # network trouble: keep the old candles; the freshness checks will stop trading
        log.warning("candle_refresh_failed", granularity=g.value, error=f"{type(exc).__name__}: {exc}"[:300])
        return {"granularity": g.value, "stored": 0, "error": type(exc).__name__}
    return {"granularity": g.value, "stored": n}
