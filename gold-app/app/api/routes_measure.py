"""Measurement and reliability views: rejection attribution (JSON + CSV), the referee, data quality, decision
states, the worker's persisted state and the Claude call log. Read-only except the two "run" buttons, which only
compute reports. Nothing here can enable trading."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse
from sqlalchemy import select

from app.api.deps import container
from app.api.routes_dashboard import _candles, _gran, _heavy
from app.backtesting import attribution, measurement
from app.backtesting.metrics import as_jsonable
from app.container import Container
from app.domain.models import LLMCallRow
from app.llm.client import build_client
from app.market_data import quality_service
from app.storage.database import session_scope
from app.storage.reliability import DecisionStates, Jobs, WorkerState
from app.workers import alive

router = APIRouter(prefix="/api", tags=["measurement"])


def data_quality_for(c: Container, granularity: str | None = None) -> dict[str, Any]:
    g = _gran(granularity, c)
    df = c.candles.load(g, limit=quality_service.load_config()["timeframes"][g.value]["history_bars"] + 400)
    q = quality_service.evaluate(df, g, c.sessions, c.provider.name, c.secondary_name, c.settings.orders_allowed)
    return q.as_dict()


@router.get("/data-quality")
def data_quality(granularity: str | None = None, c: Container = Depends(container)) -> dict[str, Any]:
    return data_quality_for(c, granularity)


def worker_view(c: Container) -> dict[str, Any]:
    with session_scope(c.sessions) as s:
        row = WorkerState(s).get()
        jobs = [{"job_id": j.job_id, "status": j.status, "finished_at": str(j.finished_at or "")}
                for j in Jobs(s).latest(10)]
        state = None if row is None else {k: (str(v) if isinstance(v, datetime) else v) for k, v in {
            "status": row.status, "started_at": row.started_at, "last_pass_at": row.last_pass_at,
            "last_processed_candle": row.last_processed_candle, "consecutive_failures": row.consecutive_failures,
            "last_error": row.last_error, "detail": row.detail}.items()}
    seen = alive.last_seen()
    return {"state": state, "heartbeat": seen.isoformat() if seen else None,
            "heartbeat_age_s": round((datetime.now(UTC) - seen).total_seconds()) if seen else None, "jobs": jobs}


@router.get("/worker")
def worker(c: Container = Depends(container)) -> dict[str, Any]:
    return worker_view(c)


@router.get("/decision-states")
def decision_states(n: int = Query(30, ge=1, le=500), c: Container = Depends(container)) -> dict[str, Any]:
    with session_scope(c.sessions) as s:
        rows = DecisionStates(s).latest(n)
        return {"states": [{"checked_at": str(r.checked_at), "granularity": r.granularity, "state": r.state,
                            "candle_time": str(r.candle_time) if r.candle_time else None,
                            "data_status": r.data_status, "reasons": r.reasons, "proposal_id": r.proposal_id,
                            "detail": r.detail} for r in rows]}


@router.get("/attribution")
def attribution_latest() -> dict[str, Any]:
    return attribution.latest() or {"note": "No report yet: press Run, or run scripts/measure.py on the laptop."}


@router.get("/attribution.csv", response_class=PlainTextResponse)
def attribution_csv(granularity: str = "H1") -> PlainTextResponse:
    rep = attribution.latest().get(granularity)
    if not rep:
        raise HTTPException(404, f"no attribution report for {granularity} yet")
    return PlainTextResponse(attribution.to_csv(rep), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="gold-attribution-{granularity}.csv"'})


@router.post("/measure")
def measure(granularity: str = "H1", source: str = Query("long", pattern="^(auto|long|stored)$"),
            c: Container = Depends(container)) -> dict[str, Any]:
    """Runs the attribution report, the three-version comparison and the referee on the same candles."""
    g = _gran(granularity, c)
    if not _heavy.acquire(blocking=False):
        raise HTTPException(409, "a test is already running")
    try:
        df = _candles(c, g, source, 100_000)
        if len(df) < 1200:
            raise HTTPException(400, f"only {len(df)} {g.value} candles: a fair measurement needs at least 1,200")
        llm = build_client(c.sessions, c.settings.anthropic_api_key.get_secret_value())
        res = measurement.run(df, g, c.limits, c.instrument, c.blackout, source=source, llm=llm)
        return as_jsonable({"attribution": res["attribution"], "referee": res["referee"]})
    finally:
        _heavy.release()


@router.get("/referee")
def referee_latest() -> dict[str, Any]:
    return measurement.latest_referee() or {"note": "No referee report yet."}


@router.get("/llm-calls")
def llm_calls(n: int = Query(20, ge=1, le=200), c: Container = Depends(container)) -> dict[str, Any]:
    with session_scope(c.sessions) as s:
        rows = list(s.scalars(select(LLMCallRow).order_by(LLMCallRow.id.desc()).limit(n)))
        return {"calls": [{"purpose": r.purpose, "model": r.model, "prompt_version": r.prompt_version,
                           "requested_at": str(r.requested_at), "responded_at": str(r.responded_at or ""),
                           "ok": r.ok, "validation": r.validation, "input_tokens": r.input_tokens,
                           "output_tokens": r.output_tokens, "cost_usd": r.cost_usd, "error": r.error[:200]}
                          for r in rows],
                "key_set": bool(c.settings.anthropic_api_key.get_secret_value())}


@router.get("/experiment")
def experiment_latest() -> dict[str, Any]:
    from app.backtesting import experiment
    return experiment.latest() or {"note": "No timeframe experiment yet: press Run, or run "
                                           "scripts/timeframe_experiment.py on the laptop."}


@router.get("/forward")
def forward_record() -> dict[str, Any]:
    """The forward (day-by-day) paper record per strategy and timeframe, with yesterday's trades and drift status."""
    from app.backtesting import experiment, forward
    return as_jsonable({**forward.summary(experiment_report=experiment.latest()),
                        "leaders": forward.leaders_summary(), "candidates": forward.candidates_summary()})


@router.get("/reminders")
def reminder_answers() -> dict[str, Any]:
    """Taken / Skipped answers to the entry reminders, per strategy and timeframe (Demo only)."""
    from app import reminders
    return as_jsonable(reminders.summary())


@router.get("/experiment/registry")
def experiment_registry(n: int = Query(30, ge=1, le=200)) -> dict[str, Any]:
    """The append-only list of experiment runs (code, data and design hashes, holdout state, labels)."""
    from app.backtesting import registry
    return {"runs": registry.history(n=n)}


@router.post("/experiment")
def experiment_run(source: str = Query("both", pattern="^(both|stored)$"),
                   provider: str | None = Query(None, pattern="^(yahoo|deriv|twelvedata|oanda|csv)$"),
                   lookahead: bool = True, c: Container = Depends(container)) -> dict[str, Any]:
    """Runs the controlled multi-timeframe experiment (computes a report only; it cannot trade)."""
    from app.backtesting import experiment
    if not _heavy.acquire(blocking=False):
        raise HTTPException(409, "a test is already running")
    try:
        from app.context.point_in_time import backtest_blackout
        from app.market_data import manifest
        m5, label = experiment.dataset(c, source, provider)
        try:
            news = backtest_blackout(c.sessions, c.settings.news_blackouts_config)
            rep = experiment.run(m5, c.limits, c.instrument, news, label, check_lookahead=lookahead,
                                 manifest=manifest.latest(provider or c.provider.name))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        experiment.save(rep)
        return as_jsonable(rep)
    finally:
        _heavy.release()
