"""Paper executor: simulated demo fills kept in the database. No network, no broker, no real money.

Fills: BUY at the ask, SELL at the bid (the spread is paid on entry), plus optional slippage. The stop and target
are watched on every update; if one candle touches both, the stop is assumed first (the cautious choice).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy.orm import Session, sessionmaker

from app.domain.enums import ExitReason, OrderStatus, PositionStatus, Side
from app.domain.schemas import OrderRequest, OrderResult, PositionView, Quote
from app.execution.base import Executor, require_demo, require_enabled
from app.settings import Settings
from app.storage.database import session_scope
from app.storage.repositories import PositionRepository


def pnl(side: Side, units: float, entry: float, exit_price: float) -> float:
    return round(side.sign * (exit_price - entry) * units, 2)


class PaperExecutor(Executor):
    name = "paper"

    def __init__(self, settings: Settings, sessions: sessionmaker[Session], slippage: float = 0.0) -> None:
        super().__init__(settings)
        self.sessions, self.slippage = sessions, slippage

    def submit(self, order: OrderRequest, quote: Quote) -> tuple[OrderResult, PositionView | None]:
        require_demo(self.settings)
        require_enabled(self.settings)
        price = (quote.ask + self.slippage) if order.side is Side.BUY else (quote.bid - self.slippage)
        if order.side.sign * (price - order.stop_loss) <= 0:
            return OrderResult(client_order_id=order.client_order_id, status=OrderStatus.REJECTED,
                               reason="fill price is beyond the stop-loss"), None
        pos = PositionView(position_id=f"paper-{uuid.uuid4().hex[:16]}", client_order_id=order.client_order_id,
                           side=order.side, units=order.units, entry_price=round(price, 3), stop_loss=order.stop_loss,
                           take_profit=order.take_profit, opened_at=quote.time)
        with session_scope(self.sessions) as s:
            PositionRepository(s).add(pos, self.name)
        return OrderResult(client_order_id=order.client_order_id, status=OrderStatus.FILLED,
                           broker_order_id=pos.position_id, fill_price=pos.entry_price, units=order.units,
                           time=quote.time), pos

    def open_positions(self) -> list[PositionView]:
        with session_scope(self.sessions) as s:
            return PositionRepository(s).open()

    def update(self, quote: Quote, high: float | None = None, low: float | None = None,
               when: datetime | None = None) -> list[tuple[PositionView, float, ExitReason]]:
        when = when or quote.time
        closed = []
        with session_scope(self.sessions) as s:
            repo = PositionRepository(s)
            for p in repo.open():
                exit_side = quote.bid if p.side is Side.BUY else quote.ask        # where we could close now
                hi = max(high if high is not None else exit_side, exit_side)
                lo = min(low if low is not None else exit_side, exit_side)
                hit_stop = lo <= p.stop_loss if p.side is Side.BUY else hi >= p.stop_loss
                hit_target = p.take_profit is not None and (hi >= p.take_profit if p.side is Side.BUY
                                                            else lo <= p.take_profit)
                if hit_stop or hit_target:
                    reason = ExitReason.STOP if hit_stop else ExitReason.TARGET
                    price = p.stop_loss if hit_stop else float(p.take_profit)  # type: ignore[arg-type]
                    result = pnl(p.side, p.units, p.entry_price, price)
                    repo.close(p.position_id, price, reason, when, result)
                    closed.append((p.model_copy(update={"status": PositionStatus.CLOSED, "exit_price": price,
                                                        "exit_reason": reason, "realized_pnl": result}),
                                   result, reason))
                else:
                    repo.mark(p.position_id, pnl(p.side, p.units, p.entry_price, exit_side))
        return closed

    def flatten(self, quote: Quote, reason: ExitReason = ExitReason.FLATTEN) -> list[tuple[PositionView, float]]:
        require_demo(self.settings)                           # paper only; there is no live flatten anywhere
        out = []
        with session_scope(self.sessions) as s:
            repo = PositionRepository(s)
            for p in repo.open():
                price = quote.bid if p.side is Side.BUY else quote.ask
                result = pnl(p.side, p.units, p.entry_price, price)
                repo.close(p.position_id, price, reason, datetime.now(UTC), result)
                out.append((p, result))
        return out


def build_paper(settings: Settings, sessions: sessionmaker[Session]) -> PaperExecutor:
    return PaperExecutor(settings, sessions)
