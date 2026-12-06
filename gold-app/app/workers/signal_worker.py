"""Signal worker: newest closed candle -> agents -> proposal -> risk engine -> (paper mode only) demo order.

Every run writes one journal row, NO_TRADE included. Each candle is decided once (its proposal id is unique), and
each order id is derived from the proposal, so a restart or a retry can never trade the same candle twice.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select

from app.container import Container
from app.domain.enums import OrderStatus
from app.domain.errors import DuplicateOrderError, OrderRejectedError, SafetyError
from app.domain.models import SafetyEventRow
from app.domain.schemas import OrderRequest, Quote, RiskDecision
from app.logging_config import get_logger
from app.risk.risk_engine import RiskContext
from app.storage.database import session_scope
from app.storage.repositories import Controls, JournalRepository, OrderRepository, PositionRepository, SafetyLog

log = get_logger("signal_worker")


def get_quote(c: Container) -> tuple[Quote | None, bool]:
    try:
        return c.provider.quote()
    except Exception as exc:  # a missing price means NO order, never a crash
        log.warning("quote_failed", error=type(exc).__name__)
        return None, True


def reconciliation_failed(c: Container) -> bool:
    with session_scope(c.sessions) as s:
        last = s.scalars(select(SafetyEventRow).where(SafetyEventRow.kind.like("reconciliation%"))
                         .order_by(SafetyEventRow.time.desc()).limit(1)).first()
        return last is not None and last.kind == "reconciliation_failed"


def risk_context(c: Container, now: datetime, quote: Quote | None, assumed: bool, last_close: datetime | None,
                 atr: float | None) -> RiskContext:
    midnight = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    with session_scope(c.sessions) as s:
        pos = PositionRepository(s)
        open_n, pnl_today = len(pos.open()), pos.realized_since(midnight) + pos.unrealized()
        trades_today = OrderRepository(s).filled_since(midnight)
        streak, last_loss = pos.losing_streak()
        paused = Controls(s).paused()
    st = c.settings
    return RiskContext(now=now, mode=st.mode, demo_confirmed=st.demo_confirmed, trading_enabled=st.trading_enabled,
                       quote=quote, quote_is_assumed=assumed, last_candle_close=last_close,
                       granularity=st.granularity, atr=atr, open_positions=open_n, trades_today=trades_today,
                       pnl_today=pnl_today, losing_streak=streak, last_loss_at=last_loss, paused_by_user=paused)


def run_once(c: Container, now: datetime | None = None, quote: Quote | None = None,
             assumed: bool = True) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    g = c.settings.granularity
    df = c.candles.load(g, limit=c.signals.params.warmup + 120)
    if quote is None:
        quote, assumed = get_quote(c)
    proposal, opinions = c.signals.analyze(df, g, quote, now)
    with session_scope(c.sessions) as s:
        if JournalRepository(s).exists(proposal.proposal_id):
            return {"status": "already decided", "proposal_id": proposal.proposal_id}

    risk: RiskDecision | None = None
    order_result = None
    if c.signals.is_trade(proposal):
        atr = next((o.facts.get("atr") for o in opinions if o.agent == "strategy"), None)
        last_close = (df.index[-1] + timedelta(seconds=g.seconds)).to_pydatetime() if len(df) else None
        ctx = risk_context(c, now, quote, assumed, last_close, float(atr) if atr is not None else None)
        risk = c.risk.check(proposal, ctx)
        if risk.approved and reconciliation_failed(c):
            risk = RiskDecision(approved=False, reasons=["last reconciliation found differences: no new orders"])
        if risk.approved and c.executor is not None and quote is not None:
            order_result = place(c, proposal.proposal_id, risk, proposal, quote)
            if order_result.get("status") != OrderStatus.FILLED.value:
                risk = RiskDecision(approved=False, reasons=risk.reasons + [f"order not filled: "
                                                                            f"{order_result.get('reason')}"],
                                    client_order_id=risk.client_order_id)
    with session_scope(c.sessions) as s:
        JournalRepository(s).record(proposal, opinions, risk, c.settings.mode.value)
    if c.signals.is_trade(proposal):
        alert(c, proposal, risk, order_result)
    out = {"status": "decided", "proposal_id": proposal.proposal_id, "decision": proposal.decision.value,
           "score": proposal.score, "risk": risk.model_dump() if risk else None, "order": order_result}
    log.info("decision", **{k: v for k, v in out.items() if k != "risk"},
             risk_reasons=risk.reasons if risk else [])
    return out


def alert(c: Container, proposal: Any, risk: RiskDecision | None, order: dict[str, Any] | None) -> None:
    """One phone alert per BUY/SELL proposal: the advice, its levels, and what the risk engine did with it."""
    side = proposal.decision.value
    levels = f"entry {proposal.entry:,.2f}, stop {proposal.stop_loss:,.2f}, target {proposal.take_profit:,.2f}"
    if order and order.get("status") == OrderStatus.FILLED.value:
        verdict = f"DEMO order filled at {order.get('fill_price'):,.2f}, {order.get('units'):g} oz"
    elif risk is not None and risk.approved:
        verdict = "risk check passed (research mode: advice only, no order)"
    else:
        verdict = "not placed: " + "; ".join((risk.reasons if risk else [])[:3])
    c.notifier.send(f"Gold {side} {proposal.granularity.value} (score {proposal.score:.2f})",
                    f"{levels}\n{verdict}\nScore = how much the agents agree, not a chance of profit.",
                    priority="high" if order else "default", tags="chart_with_upwards_trend")


def place(c: Container, proposal_id: str, risk: RiskDecision, proposal: Any, quote: Quote) -> dict[str, Any]:
    """Validated order -> idempotency check -> executor. Every refusal is logged to the safety log."""
    assert c.executor is not None
    try:
        order = OrderRequest(client_order_id=risk.client_order_id or "", proposal_id=proposal_id,
                             side=proposal.side, units=risk.units, expected_price=proposal.entry,
                             stop_loss=proposal.stop_loss, take_profit=proposal.take_profit)
    except ValueError as exc:
        with session_scope(c.sessions) as s:
            SafetyLog(s).log("order_invalid", str(exc)[:500], proposal_id=proposal_id)
        return {"status": OrderStatus.REJECTED.value, "reason": "order failed validation"}
    try:
        with session_scope(c.sessions) as s:
            orders = OrderRepository(s)
            if orders.get(order.client_order_id) is not None:
                raise DuplicateOrderError(order.client_order_id)
            orders.add(order, c.executor.name, OrderStatus.SUBMITTED)
        result, _ = c.executor.submit(order, quote)
    except (OrderRejectedError, SafetyError) as exc:
        with session_scope(c.sessions) as s:
            SafetyLog(s).log("order_refused", str(exc), client_order_id=order.client_order_id)
            if not isinstance(exc, DuplicateOrderError):
                row = OrderRepository(s).get(order.client_order_id)
                if row is not None:
                    row.status, row.reason = OrderStatus.REJECTED.value, str(exc)
        return {"status": OrderStatus.REJECTED.value, "reason": str(exc), "client_order_id": order.client_order_id}
    with session_scope(c.sessions) as s:
        OrderRepository(s).apply(result)
    return result.model_dump(mode="json")
