"""Monitoring worker: marks demo positions, closes those that hit stop or target, watches the daily loss limit,
and reconciles. Runs in every mode; with the kill switch on it still monitors, it just never opens anything."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.container import Container
from app.domain.enums import ExitReason
from app.domain.errors import SafetyError
from app.execution.order_reconciliation import reconcile
from app.logging_config import get_logger
from app.storage.database import session_scope
from app.storage.repositories import PositionRepository, SafetyLog
from app.workers.signal_worker import get_quote

log = get_logger("monitoring_worker")


def run_once(c: Container, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    if c.executor is None:
        return {"status": "research mode: nothing to monitor"}
    quote, _ = get_quote(c)
    closed: list[dict[str, Any]] = []
    if quote is not None:
        df = c.candles.load(c.settings.granularity, limit=1)
        hi = float(df["high"].iloc[-1]) if len(df) else None
        lo = float(df["low"].iloc[-1]) if len(df) else None
        for p, pnl, reason in c.executor.update(quote, hi, lo, now):
            closed.append({"position_id": p.position_id, "pnl": pnl, "reason": reason.value})
            log.info("position_closed", position_id=p.position_id, pnl=pnl, reason=reason.value)
            c.notifier.send(f"Gold demo {p.side.value} closed: {reason.value}",
                            f"{p.units:g} oz from {p.entry_price:,.2f} to {(p.exit_price or 0):,.2f}: ${pnl:+,.2f}")
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    with session_scope(c.sessions) as s:
        pos = PositionRepository(s)
        today = pos.realized_since(midnight) + pos.unrealized()
        streak, _ = pos.losing_streak()
        if today <= -c.limits.max_daily_loss_usd:
            SafetyLog(s).log("daily_loss_limit", f"demo loss today ${today:,.2f}: no new orders until tomorrow")
            if closed:
                c.notifier.send("Gold: daily loss limit hit", f"Demo loss today ${today:,.2f}. No new orders today.",
                                priority="high")
        if closed and streak >= c.limits.max_losing_streak and any(x["pnl"] <= 0 for x in closed):
            SafetyLog(s).log("losing_streak_pause", f"{streak} losses in a row: new orders pause for "
                             f"{c.limits.streak_cooldown_bars:g} candles")
            c.notifier.send(f"Gold paused: {streak} losses in a row",
                            f"New demo orders pause for {c.limits.streak_cooldown_bars:g} candles. "
                            "It keeps watching and journaling.", priority="high")
    report = reconcile(c.executor, c.sessions)
    return {"closed": closed, "pnl_today": round(today, 2), "reconciliation_ok": report.ok,
            "differences": report.differences}


def flatten_paper(c: Container, reason: str = "manual") -> dict[str, Any]:
    """Emergency: closes every open DEMO position. There is no live equivalent anywhere in this application."""
    if c.executor is None:
        raise SafetyError("flatten is only available in paper mode")
    quote, _ = get_quote(c)
    if quote is None:
        raise SafetyError("no price available to flatten at")
    done = c.executor.flatten(quote, ExitReason.FLATTEN)
    with session_scope(c.sessions) as s:
        SafetyLog(s).log("flatten", f"closed {len(done)} demo position(s): {reason}",
                         positions=[p.position_id for p, _ in done])
    return {"closed": [{"position_id": p.position_id, "pnl": pnl} for p, pnl in done]}
