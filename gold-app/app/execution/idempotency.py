"""Idempotent client order ids: the same proposal always gives the same id, so a retry or a restart can never
place it twice (the orders table's primary key and the broker's client id both refuse a repeat)."""

from __future__ import annotations

import hashlib

from app.domain.schemas import TradeProposal

PREFIX = "gold"


def client_order_id(p: TradeProposal) -> str:
    key = "|".join([p.instrument, p.granularity.value, p.decision.value, p.data_time.isoformat(), p.strategy,
                    f"{p.entry:.5f}", f"{p.stop_loss:.5f}"])
    return f"{PREFIX}-{hashlib.sha256(key.encode()).hexdigest()[:24]}"
