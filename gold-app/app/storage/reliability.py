"""Repositories for the measurement and reliability tables: decision states, worker state, idempotent jobs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.domain.enums import WorkerStatus
from app.domain.models import DecisionStateRow, WorkerJobRow, WorkerStateRow


def _utc(t: datetime | None) -> datetime | None:
    if t is None:
        return None
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


class DecisionStates:
    def __init__(self, s: Session) -> None:
        self.s = s

    def last(self) -> DecisionStateRow | None:
        return self.s.scalars(select(DecisionStateRow).order_by(DecisionStateRow.id.desc()).limit(1)).first()

    def record(self, granularity: str, state: str, proposal_id: str | None, candle_time: datetime | None,
               data_status: str, reasons: list[str], detail: dict[str, Any], now: datetime | None = None) -> bool:
        """Writes a row only when the state, the proposal or the candle changed. Returns True if written."""
        prev = self.last()
        if prev is not None and prev.state == state and prev.proposal_id == proposal_id \
                and _utc(prev.candle_time) == _utc(candle_time) and prev.granularity == granularity:
            return False
        self.s.add(DecisionStateRow(checked_at=now or datetime.now(UTC), granularity=granularity, state=state,
                                    proposal_id=proposal_id, candle_time=candle_time, data_status=data_status,
                                    reasons=reasons[:10], detail=detail))
        self.s.flush()
        return True

    def latest(self, n: int = 50) -> list[DecisionStateRow]:
        return list(self.s.scalars(select(DecisionStateRow).order_by(DecisionStateRow.id.desc()).limit(n)))


class WorkerState:
    NAME = "paper_worker"

    def __init__(self, s: Session, name: str = NAME) -> None:
        self.s, self.name = s, name

    def get(self) -> WorkerStateRow | None:
        return self.s.get(WorkerStateRow, self.name)

    def set(self, status: WorkerStatus, **fields: Any) -> WorkerStateRow:
        row = self.get()
        if row is None:
            row = WorkerStateRow(name=self.name, status=status.value, last_error="", consecutive_failures=0, detail={})
            self.s.add(row)
        row.status = status.value
        for k, v in fields.items():
            setattr(row, k, v)
        self.s.flush()
        return row


class Jobs:
    """A job id names exactly what is processed, e.g. 'signal:H1:2026-12-07T09:00:00+00:00'. A finished job is
    never run again, so restarts and retries cannot repeat work (or place a second demo order)."""

    def __init__(self, s: Session) -> None:
        self.s = s

    def done(self, job_id: str) -> bool:
        row = self.s.get(WorkerJobRow, job_id)
        return row is not None and row.status == "done"

    def start(self, job_id: str, kind: str) -> None:
        row = self.s.get(WorkerJobRow, job_id)
        if row is None:
            self.s.add(WorkerJobRow(job_id=job_id, kind=kind, status="started", result={}))
        else:
            row.status = "started"
        self.s.flush()

    def finish(self, job_id: str, result: dict[str, Any], ok: bool = True) -> None:
        row = self.s.get(WorkerJobRow, job_id)
        if row is None:
            return
        row.status, row.finished_at = ("done" if ok else "failed"), datetime.now(UTC)
        row.result = {k: v for k, v in result.items() if isinstance(v, str | int | float | bool | type(None))}
        self.s.flush()

    def latest(self, n: int = 20) -> list[WorkerJobRow]:
        return list(self.s.scalars(select(WorkerJobRow).order_by(WorkerJobRow.created_at.desc()).limit(n)))
