"""Market worker: keeps the newest closed gold candles in the database."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from app.container import Container
from app.domain.enums import Granularity
from app.logging_config import get_logger
from app.settings import ROOT

log = get_logger("market_worker")


def run_once(c: Container, granularity: Granularity | None = None, count: int = 500) -> dict[str, Any]:
    g = granularity or c.settings.granularity
    try:
        n = c.candles.refresh(g, count)
    except Exception as exc:  # network trouble: keep the old candles; the freshness checks will stop trading
        log.warning("candle_refresh_failed", granularity=g.value, error=f"{type(exc).__name__}: {exc}"[:300])
        return {"granularity": g.value, "stored": 0, "error": type(exc).__name__,
                "secondary": c.candles.refresh_secondary(g)}
    return {"granularity": g.value, "stored": n, "secondary": c.candles.refresh_secondary(g)}


# Yahoo only serves about 60 days of 5- and 15-minute gold candles (and about 2 years of hourly). Storing them every
# few hours lets the database build the longer intraday history the SMC research needs (M15 confirmation, M5).
ARCHIVE = (Granularity.M5, Granularity.M15, Granularity.H1, Granularity.H4)
ARCHIVE_EVERY_S = 6 * 3600
STAMP = ROOT / "data" / "intraday_archive.stamp"


def archive(c: Container, now: float | None = None, stamp: Path = STAMP) -> dict[str, Any]:
    """Every 6 hours: store everything the provider has for the intraday timeframes. Existing rows are replaced
    by the same candle, so nothing is lost and nothing is duplicated."""
    t = time.time() if now is None else now
    try:
        last = float(stamp.read_text())
    except (OSError, ValueError):
        last = 0.0
    if t - last < ARCHIVE_EVERY_S:
        return {"skipped": "archived recently"}
    out: dict[str, Any] = {}
    for g in ARCHIVE:
        try:
            out[g.value] = c.candles.refresh(g, 50_000)
        except Exception as exc:  # one missing timeframe must not stop the others
            log.warning("archive_failed", granularity=g.value, error=f"{type(exc).__name__}: {exc}"[:300])
            out[g.value] = {"error": type(exc).__name__}
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(str(t))
    return out
