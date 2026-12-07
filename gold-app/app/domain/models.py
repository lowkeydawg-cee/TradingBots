"""SQLAlchemy 2 ORM tables. Every decision (NO_TRADE too), order, position and safety event is stored."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map = {datetime: DateTime(timezone=True), dict[str, Any]: JSON, list[Any]: JSON}


class CandleRow(Base):
    __tablename__ = "candles"
    instrument: Mapped[str] = mapped_column(String(16), primary_key=True)
    granularity: Mapped[str] = mapped_column(String(8), primary_key=True)
    time: Mapped[datetime] = mapped_column(primary_key=True)
    open: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)
    volume: Mapped[float] = mapped_column(Float, default=0.0)
    source: Mapped[str] = mapped_column(String(16))
    fetched_at: Mapped[datetime] = mapped_column(default=_now)


class DecisionRow(Base):
    """The trade journal: one row per analysis, whatever the outcome."""

    __tablename__ = "decisions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    proposal_id: Mapped[str] = mapped_column(String(64), unique=True)
    granularity: Mapped[str] = mapped_column(String(8))
    decision: Mapped[str] = mapped_column(String(8))
    entry: Mapped[float | None] = mapped_column(Float, nullable=True)
    stop_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    take_profit: Mapped[float | None] = mapped_column(Float, nullable=True)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    strategy: Mapped[str] = mapped_column(String(64))
    regime: Mapped[str] = mapped_column(String(16))
    rationale: Mapped[list[Any]] = mapped_column(default=list)
    opinions: Mapped[list[Any]] = mapped_column(default=list)
    data_time: Mapped[datetime] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(default=_now)
    mode: Mapped[str] = mapped_column(String(16))
    risk_approved: Mapped[bool] = mapped_column(Boolean, default=False)
    risk_reasons: Mapped[list[Any]] = mapped_column(default=list)
    client_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    __table_args__ = (Index("ix_decisions_created", "created_at"),)


class OrderRow(Base):
    __tablename__ = "orders"
    client_order_id: Mapped[str] = mapped_column(String(64), primary_key=True)   # idempotency key
    proposal_id: Mapped[str] = mapped_column(String(64))
    instrument: Mapped[str] = mapped_column(String(16))
    side: Mapped[str] = mapped_column(String(4))
    units: Mapped[float] = mapped_column(Float)
    expected_price: Mapped[float] = mapped_column(Float)
    stop_loss: Mapped[float] = mapped_column(Float)
    take_profit: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(12))
    executor: Mapped[str] = mapped_column(String(24))
    broker_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    fill_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    reason: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=_now)
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)


class PositionRow(Base):
    __tablename__ = "positions"
    position_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    client_order_id: Mapped[str] = mapped_column(String(64), unique=True)
    instrument: Mapped[str] = mapped_column(String(16))
    side: Mapped[str] = mapped_column(String(4))
    units: Mapped[float] = mapped_column(Float)
    entry_price: Mapped[float] = mapped_column(Float)
    stop_loss: Mapped[float] = mapped_column(Float)
    take_profit: Mapped[float | None] = mapped_column(Float, nullable=True)
    opened_at: Mapped[datetime] = mapped_column()
    status: Mapped[str] = mapped_column(String(8))
    executor: Mapped[str] = mapped_column(String(24))
    exit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    exit_reason: Mapped[str | None] = mapped_column(String(16), nullable=True)
    closed_at: Mapped[datetime | None] = mapped_column(nullable=True)
    realized_pnl: Mapped[float] = mapped_column(Float, default=0.0)
    unrealized_pnl: Mapped[float] = mapped_column(Float, default=0.0)
    __table_args__ = (Index("ix_positions_status", "status"),)


class SafetyEventRow(Base):
    """Kill switch hits, rejected orders, reconciliation differences, flattens, startup refusals."""

    __tablename__ = "safety_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    time: Mapped[datetime] = mapped_column(default=_now)
    kind: Mapped[str] = mapped_column(String(32))
    message: Mapped[str] = mapped_column(Text)
    detail: Mapped[dict[str, Any]] = mapped_column(default=dict)


class ControlRow(Base):
    """Switches set from the dashboard. They can only make the app safer than its .env allows."""

    __tablename__ = "controls"
    key: Mapped[str] = mapped_column(String(32), primary_key=True)
    value: Mapped[str] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)


class BacktestRunRow(Base):
    __tablename__ = "backtest_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(default=_now)
    granularity: Mapped[str] = mapped_column(String(8))
    strategy: Mapped[str] = mapped_column(String(64))
    params: Mapped[dict[str, Any]] = mapped_column(default=dict)
    metrics: Mapped[dict[str, Any]] = mapped_column(default=dict)
    start: Mapped[datetime] = mapped_column()
    end: Mapped[datetime] = mapped_column()


# --- measurement and reliability tables (2026-12-07). New tables only: existing ones are never altered, because
# the laptop creates tables with create_all, which does not add columns to a table that already exists. ---------------
class DecisionStateRow(Base):
    """The exact state of each decision pass (see DecisionState). A row is written when the state or the candle
    changes, so a quiet hour adds nothing."""

    __tablename__ = "decision_states"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    checked_at: Mapped[datetime] = mapped_column(default=_now)
    granularity: Mapped[str] = mapped_column(String(8))
    state: Mapped[str] = mapped_column(String(24))
    proposal_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    candle_time: Mapped[datetime | None] = mapped_column(nullable=True)
    data_status: Mapped[str] = mapped_column(String(16), default="")
    reasons: Mapped[list[Any]] = mapped_column(default=list)
    detail: Mapped[dict[str, Any]] = mapped_column(default=dict)
    __table_args__ = (Index("ix_decision_states_checked", "checked_at"),)


class DataSourceRow(Base):
    """One row per market data source and timeframe: when it last worked, its errors and what it returned."""

    __tablename__ = "data_sources"
    key: Mapped[str] = mapped_column(String(48), primary_key=True)          # "<source>:<role>:<granularity>"
    source: Mapped[str] = mapped_column(String(24))
    role: Mapped[str] = mapped_column(String(12))                           # primary | secondary
    granularity: Mapped[str] = mapped_column(String(8))
    last_success_at: Mapped[datetime | None] = mapped_column(nullable=True)
    last_attempt_at: Mapped[datetime | None] = mapped_column(nullable=True)
    last_error: Mapped[str] = mapped_column(Text, default="")
    error_count: Mapped[int] = mapped_column(Integer, default=0)
    consecutive_errors: Mapped[int] = mapped_column(Integer, default=0)
    last_rows: Mapped[int] = mapped_column(Integer, default=0)
    last_duplicates: Mapped[int] = mapped_column(Integer, default=0)
    has_bid_ask: Mapped[bool] = mapped_column(Boolean, default=False)
    last_candle_time: Mapped[datetime | None] = mapped_column(nullable=True)  # newest candle it returned (open time)
    last_close: Mapped[float | None] = mapped_column(Float, nullable=True)     # and that candle's close
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)


class WorkerStateRow(Base):
    """The worker's persisted state: status, the last candle it processed and its recent failures."""

    __tablename__ = "worker_state"
    name: Mapped[str] = mapped_column(String(32), primary_key=True)
    status: Mapped[str] = mapped_column(String(24))
    started_at: Mapped[datetime | None] = mapped_column(nullable=True)
    last_pass_at: Mapped[datetime | None] = mapped_column(nullable=True)
    last_processed_candle: Mapped[datetime | None] = mapped_column(nullable=True)
    last_error: Mapped[str] = mapped_column(Text, default="")
    consecutive_failures: Mapped[int] = mapped_column(Integer, default=0)
    detail: Mapped[dict[str, Any]] = mapped_column(default=dict)
    updated_at: Mapped[datetime] = mapped_column(default=_now, onupdate=_now)


class WorkerJobRow(Base):
    """Idempotent jobs: the id is derived from what the job processes (e.g. signal:H1:<candle time>), so a
    restart finds it already done instead of doing it again."""

    __tablename__ = "worker_jobs"
    job_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    kind: Mapped[str] = mapped_column(String(24))
    status: Mapped[str] = mapped_column(String(12))                         # started | done | failed
    created_at: Mapped[datetime] = mapped_column(default=_now)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)
    result: Mapped[dict[str, Any]] = mapped_column(default=dict)


class LLMCallRow(Base):
    """Every call to the language model: why, which model and prompt version, the result and its cost."""

    __tablename__ = "llm_calls"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    purpose: Mapped[str] = mapped_column(String(32))
    subject: Mapped[str] = mapped_column(String(128), default="")
    model: Mapped[str] = mapped_column(String(48))
    prompt_version: Mapped[str] = mapped_column(String(32))
    requested_at: Mapped[datetime] = mapped_column(default=_now)
    responded_at: Mapped[datetime | None] = mapped_column(nullable=True)
    ok: Mapped[bool] = mapped_column(Boolean, default=False)
    validation: Mapped[str] = mapped_column(String(64), default="")
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str] = mapped_column(Text, default="")
    response: Mapped[str] = mapped_column(Text, default="")
