"""The trade journal: every decision (NO_TRADE too) with its reasons, and every demo order and position."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.storage.database import session_scope
from app.storage.repositories import JournalRepository, OrderRepository, PositionRepository, SafetyLog


def journal(sessions: sessionmaker[Session], n: int = 50) -> list[dict[str, Any]]:
    with session_scope(sessions) as s:
        return [{"time": r.created_at.isoformat(), "candle_close": r.data_time.isoformat(), "decision": r.decision,
                 "granularity": r.granularity, "score": r.score, "entry": r.entry, "stop_loss": r.stop_loss,
                 "take_profit": r.take_profit, "regime": r.regime, "risk_approved": r.risk_approved,
                 "risk_reasons": r.risk_reasons, "rationale": r.rationale, "opinions": r.opinions,
                 "client_order_id": r.client_order_id, "mode": r.mode} for r in JournalRepository(s).latest(n)]


def orders(sessions: sessionmaker[Session], n: int = 50) -> list[dict[str, Any]]:
    with session_scope(sessions) as s:
        return [{"client_order_id": r.client_order_id, "time": r.created_at.isoformat(), "side": r.side,
                 "units": r.units, "expected_price": r.expected_price, "fill_price": r.fill_price,
                 "stop_loss": r.stop_loss, "take_profit": r.take_profit, "status": r.status, "reason": r.reason,
                 "executor": r.executor} for r in OrderRepository(s).latest(n)]


def positions(sessions: sessionmaker[Session], n: int = 100) -> list[dict[str, Any]]:
    with session_scope(sessions) as s:
        return [p.model_dump(mode="json") for p in PositionRepository(s).all(n)]


def safety_events(sessions: sessionmaker[Session], n: int = 50) -> list[dict[str, Any]]:
    with session_scope(sessions) as s:
        return [{"time": r.time.isoformat(), "kind": r.kind, "message": r.message, "detail": r.detail}
                for r in SafetyLog(s).latest(n)]
