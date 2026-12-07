"""Repositories: the only code that reads or writes tables. Each takes an open Session."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.domain.enums import INSTRUMENT, ExitReason, Granularity, OrderStatus, PositionStatus, Side
from app.domain.models import (
    BacktestRunRow,
    CandleRow,
    ControlRow,
    DecisionRow,
    OrderRow,
    PositionRow,
    SafetyEventRow,
)
from app.domain.schemas import AgentOpinion, OrderRequest, OrderResult, PositionView, RiskDecision, TradeProposal
from app.market_data.base import on_grid

OHLCV = ["open", "high", "low", "close", "volume"]


class CandleRepository:
    def __init__(self, s: Session) -> None:
        self.s = s

    def upsert(self, granularity: Granularity, df: pd.DataFrame, source: str) -> int:
        """Stores candles (index = open time, UTC). Existing candles are replaced. Returns how many."""
        n = 0
        for t, row in df.iterrows():
            ts = pd.Timestamp(t)
            self.s.merge(CandleRow(instrument=INSTRUMENT, granularity=granularity.value, time=ts.to_pydatetime(),
                                   open=float(row["open"]), high=float(row["high"]), low=float(row["low"]),
                                   close=float(row["close"]), volume=float(row.get("volume", 0.0) or 0.0),
                                   source=source))
            n += 1
        self.s.flush()
        return n

    def load(self, granularity: Granularity, start: datetime | None = None, end: datetime | None = None,
             limit: int | None = None, source: str | None = None) -> pd.DataFrame:
        q = select(CandleRow).where(CandleRow.instrument == INSTRUMENT, CandleRow.granularity == granularity.value)
        if source is not None:                       # one provider only (never mix providers in one dataset)
            q = q.where(CandleRow.source == source)
        if start is not None:
            q = q.where(CandleRow.time >= start)
        if end is not None:
            q = q.where(CandleRow.time < end)
        q = q.order_by(CandleRow.time.desc())
        if limit:
            q = q.limit(limit)
        rows = list(self.s.scalars(q))[::-1]
        if not rows:
            return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], tz="UTC"))
        idx = pd.DatetimeIndex([pd.Timestamp(r.time) for r in rows])
        idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        df = pd.DataFrame([[r.open, r.high, r.low, r.close, r.volume] for r in rows], index=idx, columns=OHLCV)
        return on_grid(df, granularity.seconds)        # ignores still-forming rows stored before they were filtered

    def latest_time(self, granularity: Granularity) -> datetime | None:
        t = self.s.scalar(select(func.max(CandleRow.time)).where(CandleRow.granularity == granularity.value))
        return pd.Timestamp(t).tz_localize("UTC").to_pydatetime() if t is not None and t.tzinfo is None else t


class JournalRepository:
    """Every decision, NO_TRADE included, with the agents' opinions and the risk engine's verdict."""

    def __init__(self, s: Session) -> None:
        self.s = s

    def record(self, p: TradeProposal, opinions: list[AgentOpinion], risk: RiskDecision | None, mode: str) -> None:
        self.s.add(DecisionRow(
            proposal_id=p.proposal_id, granularity=p.granularity.value, decision=p.decision.value, entry=p.entry,
            stop_loss=p.stop_loss, take_profit=p.take_profit, score=p.score, strategy=p.strategy,
            regime=p.regime.value, rationale=list(p.rationale), opinions=[o.model_dump(mode="json") for o in opinions],
            data_time=p.data_time, created_at=p.created_at, mode=mode,
            risk_approved=bool(risk and risk.approved), risk_reasons=list(risk.reasons) if risk else [],
            client_order_id=risk.client_order_id if risk else None))
        self.s.flush()

    def exists(self, proposal_id: str) -> bool:
        return self.s.scalar(select(DecisionRow.id).where(DecisionRow.proposal_id == proposal_id)) is not None

    def latest(self, n: int = 50) -> list[DecisionRow]:
        return list(self.s.scalars(select(DecisionRow).order_by(DecisionRow.created_at.desc()).limit(n)))


class OrderRepository:
    def __init__(self, s: Session) -> None:
        self.s = s

    def get(self, client_order_id: str) -> OrderRow | None:
        return self.s.get(OrderRow, client_order_id)

    def add(self, o: OrderRequest, executor: str, status: OrderStatus, reason: str = "") -> OrderRow:
        row = OrderRow(client_order_id=o.client_order_id, proposal_id=o.proposal_id, instrument=o.instrument,
                       side=o.side.value, units=o.units, expected_price=o.expected_price, stop_loss=o.stop_loss,
                       take_profit=o.take_profit, status=status.value, executor=executor, reason=reason)
        self.s.add(row)
        self.s.flush()
        return row

    def apply(self, r: OrderResult) -> None:
        row = self.get(r.client_order_id)
        if row is None:
            return
        row.status, row.broker_order_id, row.fill_price, row.reason = (r.status.value, r.broker_order_id,
                                                                         r.fill_price, r.reason)
        self.s.flush()

    def filled_since(self, since: datetime) -> int:
        return int(self.s.scalar(select(func.count()).select_from(OrderRow).where(
            OrderRow.status == OrderStatus.FILLED.value, OrderRow.created_at >= since)) or 0)

    def latest(self, n: int = 50) -> list[OrderRow]:
        return list(self.s.scalars(select(OrderRow).order_by(OrderRow.created_at.desc()).limit(n)))


def _view(r: PositionRow) -> PositionView:
    return PositionView(position_id=r.position_id, client_order_id=r.client_order_id, side=Side(r.side),
                        units=r.units, entry_price=r.entry_price, stop_loss=r.stop_loss, take_profit=r.take_profit,
                        opened_at=r.opened_at, status=PositionStatus(r.status), exit_price=r.exit_price,
                        exit_reason=ExitReason(r.exit_reason) if r.exit_reason else None, closed_at=r.closed_at,
                        realized_pnl=r.realized_pnl, unrealized_pnl=r.unrealized_pnl)


class PositionRepository:
    def __init__(self, s: Session) -> None:
        self.s = s

    def add(self, p: PositionView, executor: str) -> None:
        self.s.add(PositionRow(position_id=p.position_id, client_order_id=p.client_order_id, instrument=INSTRUMENT,
                               side=p.side.value, units=p.units, entry_price=p.entry_price, stop_loss=p.stop_loss,
                               take_profit=p.take_profit, opened_at=p.opened_at, status=p.status.value,
                               executor=executor))
        self.s.flush()

    def open(self) -> list[PositionView]:
        return [_view(r) for r in self.s.scalars(
            select(PositionRow).where(PositionRow.status == PositionStatus.OPEN.value).order_by(PositionRow.opened_at))]

    def all(self, n: int = 200) -> list[PositionView]:
        return [_view(r) for r in self.s.scalars(select(PositionRow).order_by(PositionRow.opened_at.desc()).limit(n))]

    def mark(self, position_id: str, unrealized: float) -> None:
        row = self.s.get(PositionRow, position_id)
        if row is not None:
            row.unrealized_pnl = unrealized

    def close(self, position_id: str, price: float, reason: ExitReason, when: datetime, pnl: float) -> None:
        row = self.s.get(PositionRow, position_id)
        if row is None or row.status != PositionStatus.OPEN.value:
            return
        row.status, row.exit_price, row.exit_reason = PositionStatus.CLOSED.value, price, reason.value
        row.closed_at, row.realized_pnl, row.unrealized_pnl = when, pnl, 0.0
        self.s.flush()

    def realized_since(self, since: datetime) -> float:
        return float(self.s.scalar(select(func.coalesce(func.sum(PositionRow.realized_pnl), 0.0)).where(
            PositionRow.status == PositionStatus.CLOSED.value, PositionRow.closed_at >= since)) or 0.0)

    def unrealized(self) -> float:
        return float(self.s.scalar(select(func.coalesce(func.sum(PositionRow.unrealized_pnl), 0.0)).where(
            PositionRow.status == PositionStatus.OPEN.value)) or 0.0)

    def losing_streak(self) -> tuple[int, datetime | None]:
        """Losing trades in a row, counted back from the newest closed one, and when the newest loss closed."""
        rows = self.s.execute(select(PositionRow.realized_pnl, PositionRow.closed_at).where(
            PositionRow.status == PositionStatus.CLOSED.value).order_by(PositionRow.closed_at.desc()).limit(50)).all()
        n = 0
        for pnl, _ in rows:
            if pnl > 0:
                break
            n += 1
        return n, (rows[0][1] if n else None)

    def closed(self) -> list[PositionView]:
        return [_view(r) for r in self.s.scalars(select(PositionRow).where(
            PositionRow.status == PositionStatus.CLOSED.value).order_by(PositionRow.closed_at))]


class Controls:
    """Dashboard switches. PAUSE stops new demo orders (monitoring continues); it never enables anything."""

    PAUSE = "orders_paused"

    def __init__(self, s: Session) -> None:
        self.s = s

    def get(self, key: str, default: str = "") -> str:
        row = self.s.get(ControlRow, key)
        return row.value if row is not None else default

    def set(self, key: str, value: str) -> None:
        row = self.s.get(ControlRow, key)
        if row is None:
            self.s.add(ControlRow(key=key, value=value))
        else:
            row.value = value
        self.s.flush()

    def paused(self) -> bool:
        return self.get(self.PAUSE, "false") == "true"


class SafetyLog:
    def __init__(self, s: Session) -> None:
        self.s = s

    def log(self, kind: str, message: str, **detail: Any) -> None:
        self.s.add(SafetyEventRow(kind=kind, message=message, detail=detail))
        self.s.flush()

    def latest(self, n: int = 50) -> list[SafetyEventRow]:
        return list(self.s.scalars(select(SafetyEventRow).order_by(SafetyEventRow.time.desc()).limit(n)))


class BacktestRepository:
    def __init__(self, s: Session) -> None:
        self.s = s

    def save(self, granularity: Granularity, strategy: str, params: dict[str, Any], metrics: dict[str, Any],
             start: datetime, end: datetime) -> int:
        row = BacktestRunRow(granularity=granularity.value, strategy=strategy, params=params, metrics=metrics,
                             start=start, end=end)
        self.s.add(row)
        self.s.flush()
        return row.id

    def latest(self, n: int = 20) -> list[BacktestRunRow]:
        return list(self.s.scalars(select(BacktestRunRow).order_by(BacktestRunRow.created_at.desc()).limit(n)))
