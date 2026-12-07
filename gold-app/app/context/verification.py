"""Runs the multi-source check: reads every source, stores each reading, classifies agreement, logs incidents.

The execution source is the app's own provider (c.provider). Reference sources (c.references) are read and stored
for comparison only: nothing here hands a reference price to a strategy, the risk engine or an executor.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.context.agreement import RED, Agreement, classify, load_config
from app.context.sources import ExecutionSource, PriceSource, SourceSnapshot, configured_references
from app.domain.models import SourceAgreementRow, SourceSnapshotRow
from app.logging_config import get_logger
from app.storage.database import session_scope
from app.storage.repositories import SafetyLog

log = get_logger("verification")


def _store(s: Session, snap: SourceSnapshot) -> None:
    s.add(SourceSnapshotRow(provider=snap.provider, role=snap.role, instrument=snap.instrument, bid=snap.bid,
                            ask=snap.ask, mid=snap.mid, price_time=snap.price_time,
                            received_at=snap.received_at or datetime.now(UTC), latency_ms=snap.latency_ms,
                            age_seconds=snap.age_seconds, granularity=snap.granularity,
                            provider_status=snap.provider_status, error_status=snap.error_status))


def history(sessions: sessionmaker[Session], n: int = 200) -> dict[str, list[float]]:
    """Past raw divergences per reference (oldest first), for the futures-vs-spot basis."""
    out: dict[str, list[float]] = {}
    with session_scope(sessions) as s:
        rows = list(s.scalars(select(SourceAgreementRow).order_by(SourceAgreementRow.id.desc()).limit(n)))
        for r in reversed(rows):
            for name, info in ((r.detail or {}).get("sources") or {}).items():
                if info.get("role") == "reference" and info.get("raw_bp") is not None:
                    out.setdefault(name, []).append(float(info["raw_bp"]))
    return out


def latest(sessions: sessionmaker[Session]) -> SourceAgreementRow | None:
    with session_scope(sessions) as s:
        row = s.scalars(select(SourceAgreementRow).order_by(SourceAgreementRow.id.desc()).limit(1)).first()
        if row is not None:
            s.expunge(row)
        return row


def entries_allowed(sessions: sessionmaker[Session], max_age_s: float = 900,
                    now: datetime | None = None) -> tuple[bool, str]:
    """May a NEW paper entry be opened? Only on a recent GREEN check."""
    row = latest(sessions)
    if row is None:
        return False, "source agreement not checked yet"
    now = now or datetime.now(UTC)
    t = row.checked_at if row.checked_at.tzinfo else row.checked_at.replace(tzinfo=UTC)
    if (now - t).total_seconds() > max_age_s:
        return False, f"source agreement last checked {int((now - t).total_seconds())} s ago"
    if row.level != "GREEN":
        return False, f"source agreement {row.level}: " + "; ".join((row.reasons or [])[:2])
    return True, "source agreement GREEN"


def check(c: Any, now: datetime | None = None, references: list[PriceSource] | None = None,
          clock: Callable[[], datetime] | None = None) -> Agreement:
    now = now or datetime.now(UTC)
    clock = clock or (lambda: now)
    refs = c.references if references is None else references
    ex = ExecutionSource(c.provider).snapshot("execution", clock)
    rs = [r.snapshot("reference", clock) for r in refs]
    expected = configured_references(c.settings) if references is None else [r.name for r in refs]
    prev = latest(c.sessions)
    ag = classify(ex, rs, expected, history(c.sessions), now, load_config())
    incident = ag.level == RED and (prev is None or prev.level != RED)
    with session_scope(c.sessions) as s:
        for snap in [ex, *rs]:
            _store(s, snap)
        s.add(SourceAgreementRow(checked_at=now, level=ag.level, execution_provider=ag.execution_provider,
                                 max_divergence_bp=ag.max_divergence_bp, reasons=ag.reasons[:10],
                                 detail={"sources": ag.sources, "market_open": ag.market_open}, incident=incident))
        if incident:
            SafetyLog(s).log("data_quality_incident", "Source agreement RED: new paper entries paused. "
                             + "; ".join(ag.reasons[:3]), sources=ag.sources)
    if incident:
        c.notifier.send("Gold data-quality incident", "Price sources disagree or the execution feed is down: new "
                        "demo entries paused. " + "; ".join(ag.reasons[:2]), priority="high", tags="warning")
    log.info("source_agreement", level=ag.level, max_bp=ag.max_divergence_bp)
    return ag


def run_once(c: Any, now: datetime | None = None) -> dict[str, Any]:
    ag = check(c, now)
    return {"level": ag.level, "max_divergence_bp": ag.max_divergence_bp, "reasons": ag.reasons[:3]}


def recent_snapshots(sessions: sessionmaker[Session], n: int = 30) -> list[dict[str, Any]]:
    with session_scope(sessions) as s:
        rows = list(s.scalars(select(SourceSnapshotRow).order_by(SourceSnapshotRow.id.desc()).limit(n)))
        return [{c.name: (getattr(r, c.name).isoformat() if isinstance(getattr(r, c.name), datetime)
                          else getattr(r, c.name)) for c in SourceSnapshotRow.__table__.columns} for r in rows]
