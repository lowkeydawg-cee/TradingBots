"""Reconciliation: does our database agree with the executor, and is every open position protected?

Run by the monitoring worker. Differences are written to the safety log and stop new orders until resolved
(the signal worker refuses to trade while the last reconciliation failed).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.domain.enums import OrderStatus, PositionStatus
from app.domain.models import OrderRow, PositionRow
from app.execution.base import Executor
from app.storage.database import session_scope
from app.storage.repositories import SafetyLog


@dataclass
class ReconciliationReport:
    ok: bool
    differences: list[str] = field(default_factory=list)
    open_in_db: int = 0
    open_at_executor: int = 0


def reconcile(executor: Executor, sessions: sessionmaker[Session]) -> ReconciliationReport:
    diffs: list[str] = []
    with session_scope(sessions) as s:
        db_open = {r.position_id: r for r in s.scalars(select(PositionRow).where(
            PositionRow.status == PositionStatus.OPEN.value))}
        filled = {r.client_order_id for r in s.scalars(select(OrderRow).where(
            OrderRow.status == OrderStatus.FILLED.value))}
        with_position = set(s.scalars(select(PositionRow.client_order_id)))
        for cid in sorted(filled - with_position):
            diffs.append(f"filled order {cid} has no position")
        for pid, row in db_open.items():
            if row.client_order_id not in filled:
                diffs.append(f"position {pid} has no filled order")
            if not row.stop_loss or row.stop_loss <= 0:
                diffs.append(f"position {pid} has no protective stop")
    at_exec = {p.position_id: p for p in executor.open_positions()}
    for pid in sorted(set(db_open) - set(at_exec)):
        diffs.append(f"position {pid} is open in the database but not at the executor")
    for pid in sorted(set(at_exec) - set(db_open)):
        diffs.append(f"position {pid} is open at the executor but not in the database")
    for pid in sorted(set(at_exec) & set(db_open)):
        if abs(at_exec[pid].units - db_open[pid].units) > 1e-9:
            diffs.append(f"position {pid}: {at_exec[pid].units} units at the executor, {db_open[pid].units} stored")
    report = ReconciliationReport(not diffs, diffs, len(db_open), len(at_exec))
    with session_scope(sessions) as s:
        SafetyLog(s).log("reconciliation_ok" if report.ok else "reconciliation_failed",
                         "positions agree" if report.ok else f"{len(diffs)} difference(s)", differences=diffs,
                         executor=executor.name)
    return report
