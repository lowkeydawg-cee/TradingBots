"""Restart-safe paper worker loop.

- Persistent state (table worker_state): status, start time, last pass, the last candle processed, failures.
- Idempotent jobs (table worker_jobs): the signal job id is "signal:<timeframe>:<candle open time>", so after a
  restart the same candle is never processed twice and no second demo order can be placed for it (the order id is
  also derived from the proposal, a second lock).
- Resume: on start it reads the last processed candle. Candles that closed while it was off are counted and logged,
  and only the NEWEST is decided: deciding on old candles would act on stale prices.
- Automatic retry with bounded exponential backoff per step (60 s, 120 s, ... capped at 30 minutes).
- Statuses: RUNNING, PAUSED_STALE_DATA, PAUSED_BROKER_ERROR, PAUSED_MANUAL, STOPPED, RECOVERING.
- Never places an order itself and never enables trading; demo orders still need paper mode, the risk engine and
  two agreeing data sources (app/market_data/quality_service.py).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.container import Container
from app.domain.enums import DecisionState, WorkerStatus
from app.logging_config import get_logger
from app.storage.database import session_scope
from app.storage.reliability import Jobs, WorkerState
from app.storage.repositories import CandleRepository, Controls
from app.workers import alive, signal_worker

log = get_logger("supervisor")
BACKOFF_BASE_S = 60.0
BACKOFF_MAX_S = 1800.0
DATA_STATES = (DecisionState.DATA_STALE.value, DecisionState.DATA_UNAVAILABLE.value)

Step = Callable[[Container], dict[str, Any]]


def backoff_seconds(failures: int, base: float = BACKOFF_BASE_S, cap: float = BACKOFF_MAX_S) -> float:
    return 0.0 if failures <= 0 else min(cap, base * 2 ** (failures - 1))


@dataclass
class StepHealth:
    failures: int = 0
    next_try: float = 0.0
    last_error: str = ""


@dataclass
class Supervisor:
    c: Container
    steps: list[tuple[str, Step]]
    clock: Callable[[], float] = time.time
    now_fn: Callable[[], datetime] = lambda: datetime.now(UTC)    # noqa: E731  (tests pin the time)
    notify_every_s: float = 6 * 3600
    health: dict[str, StepHealth] = field(default_factory=dict)
    _alerted: dict[str, float] = field(default_factory=dict)

    # --- lifecycle ----------------------------------------------------------------------------------------------
    def start(self) -> dict[str, Any]:
        """Reads the persisted state. A previous run that did not stop cleanly is RECOVERING."""
        now = datetime.now(UTC)
        g = self.c.settings.granularity
        with session_scope(self.c.sessions) as s:
            ws = WorkerState(s)
            prev = ws.get()
            crashed = prev is not None and prev.status != WorkerStatus.STOPPED.value
            last = prev.last_processed_candle if prev is not None else None
            newest = CandleRepository(s).latest_time(g)
            ws.set(WorkerStatus.RECOVERING if crashed else WorkerStatus.RUNNING, started_at=now,
                   detail={"previous_status": prev.status if prev else None})
        skipped = 0
        if last is not None and newest is not None:
            df = self.c.candles.load(g, limit=5000)
            last_utc = last if last.tzinfo else last.replace(tzinfo=UTC)
            skipped = max(0, int((df.index > last_utc).sum()) - 1)
        info = {"recovering": crashed, "resume_from": str(last) if last else None, "candles_skipped": skipped}
        log.info("worker_resume", **info)
        return info

    def stop(self) -> None:
        with session_scope(self.c.sessions) as s:
            WorkerState(s).set(WorkerStatus.STOPPED)
        log.info("worker_stopped_cleanly")

    # --- one pass -----------------------------------------------------------------------------------------------
    def run_step(self, name: str, fn: Step) -> dict[str, Any]:
        h = self.health.setdefault(name, StepHealth())
        now = self.clock()
        if now < h.next_try:
            return {"skipped": f"backing off after {h.failures} failures", "retry_in_s": round(h.next_try - now)}
        try:
            out = fn(self.c)
        except Exception as exc:  # one failing step never kills the loop
            h.failures += 1
            h.last_error = f"{type(exc).__name__}: {exc}"[:300]
            h.next_try = now + backoff_seconds(h.failures)
            log.error("worker_step_failed", step=name, error=h.last_error, failures=h.failures,
                      retry_in_s=backoff_seconds(h.failures))
            if now - self._alerted.get(name, 0) > self.notify_every_s:
                self._alerted[name] = now
                self.c.notifier.send(f"Gold app: {name} step failing", f"{type(exc).__name__}. Retrying with "
                                     "backoff; data problems mean no order, never a blind one.", priority="high")
            return {"error": type(exc).__name__}
        h.failures, h.next_try, h.last_error = 0, 0.0, ""
        self._alerted.pop(name, None)
        return out

    def signal_job(self, fn: Step) -> Step:
        """Wraps the signal step in an idempotent job keyed by the newest stored candle."""
        def run(c: Container) -> dict[str, Any]:
            g = c.settings.granularity
            with session_scope(c.sessions) as s:
                newest = CandleRepository(s).latest_time(g)
            if newest is None:
                return fn(c)
            job_id = f"signal:{g.value}:{newest.isoformat()}"
            with session_scope(c.sessions) as s:
                done = Jobs(s).done(job_id)
            if done:      # never decided twice; only the data check runs, so a feed going quiet still shows
                return signal_worker.data_gate(c, self.now_fn()) or {"status": "already processed", "job_id": job_id}
            with session_scope(c.sessions) as s:
                Jobs(s).start(job_id, "signal")
            out = fn(c)
            if out.get("state") in DATA_STATES:   # not done: the same candle is retried once the data is fixed
                return out
            with session_scope(c.sessions) as s:
                Jobs(s).finish(job_id, out)
                WorkerState(s).set(WorkerStatus.RUNNING, last_processed_candle=newest)
            return out
        return run

    def one_pass(self) -> dict[str, Any]:
        out: dict[str, Any] = {"time": datetime.now(UTC).isoformat()}
        for name, fn in self.steps:
            out[name] = self.run_step(name, self.signal_job(fn) if name == "signal" else fn)
        status = self.status_after(out)
        failing = {k: v.failures for k, v in self.health.items() if v.failures}
        with session_scope(self.c.sessions) as s:
            WorkerState(s).set(status, last_pass_at=datetime.now(UTC), consecutive_failures=max(failing.values(),
                               default=0), last_error="; ".join(f"{k}: {v.last_error}" for k, v in
                                                                self.health.items() if v.failures)[:500],
                               detail={"failing_steps": failing, "signal": _brief(out.get("signal"))})
        alive.touch()
        out["worker_status"] = status.value
        return out

    def status_after(self, out: dict[str, Any]) -> WorkerStatus:
        with session_scope(self.c.sessions) as s:
            if Controls(s).paused():
                return WorkerStatus.PAUSED_MANUAL
        sig = out.get("signal") or {}
        if sig.get("state") in DATA_STATES:
            return WorkerStatus.PAUSED_STALE_DATA
        if sig.get("state") == DecisionState.PAPER_TRADE_REJECTED.value or \
                self.health.get("signal", StepHealth()).failures >= 3:
            return WorkerStatus.PAUSED_BROKER_ERROR
        return WorkerStatus.RUNNING


def _brief(x: Any) -> Any:
    if not isinstance(x, dict):
        return x
    return {k: x[k] for k in ("status", "state", "decision", "data_status", "job_id", "error", "skipped") if k in x}
