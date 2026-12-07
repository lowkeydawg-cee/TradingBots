"""Signal worker: data-quality check -> newest closed candle -> agents -> proposal -> risk engine -> (paper mode with
two agreeing data sources only) demo order.

Every pass ends in one exact DecisionState (app/domain/enums.py): bad or old data is DATA_UNAVAILABLE / DATA_STALE,
never an ordinary NO_TRADE. Each candle is decided once (its proposal id is unique), and each order id is derived
from the proposal, so a restart or a retry can never trade the same candle twice.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select

from app.container import Container
from app.domain.enums import DataStatus, DecisionState, OrderStatus
from app.domain.errors import DuplicateOrderError, OrderRejectedError, SafetyError
from app.domain.models import SafetyEventRow
from app.domain.schemas import OrderRequest, Quote, RiskDecision
from app.logging_config import get_logger
from app.market_data import quality_service
from app.market_data.quality_service import QualityStatus
from app.risk.risk_engine import RiskContext
from app.storage.database import session_scope
from app.storage.reliability import DecisionStates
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


def classify_no_trade(opinions: list[Any]) -> tuple[DecisionState, list[str]]:
    """Why a NO_TRADE proposal is NO_TRADE. Data problems found by the agents are data states, never NO_TRADE."""
    by = {o.agent: o for o in opinions}
    ctx = by.get("market_context")
    if ctx is not None and ctx.veto:
        data = [r for r in ctx.reasons if r.startswith("data:")]
        if data:
            stale = any("stale" in r or "closed" in r and "ago" in r for r in data)
            return (DecisionState.DATA_STALE if stale else DecisionState.DATA_UNAVAILABLE), data
        if any("spread" in r for r in ctx.reasons):
            return DecisionState.NO_TRADE_RISK, [r for r in ctx.reasons if "spread" in r]
    news = by.get("news")
    if news is not None and news.veto:
        return DecisionState.NO_TRADE_NEWS, list(news.reasons)
    reasons = [r for o in opinions for r in o.reasons]
    if any("session" in r and ("outside" in r or "closed" in r) for r in reasons):
        return DecisionState.NO_TRADE_SESSION, reasons[:5]
    strat = by.get("strategy")
    return DecisionState.NO_TRADE_SETUP, list(strat.reasons if strat else reasons[:5])


def data_status(c: Container, df: Any, now: datetime) -> QualityStatus:
    return quality_service.evaluate(df, c.settings.granularity, c.sessions, c.provider.name, c.secondary_name,
                                    c.settings.orders_allowed, now)


def _record_state(c: Container, state: DecisionState, q: QualityStatus, proposal_id: str | None,
                  candle_time: datetime | None, reasons: list[str], now: datetime) -> None:
    with session_scope(c.sessions) as s:
        DecisionStates(s).record(c.settings.granularity.value, state.value, proposal_id, candle_time, q.status,
                                 reasons, {"single_source": q.single_source, "data_message": q.message}, now)


def _history(c: Container) -> int:
    g = c.settings.granularity
    return max(c.signals.params.warmup + 120, quality_service.load_config()["timeframes"][g.value]["history_bars"] + 20)


def data_gate(c: Container, now: datetime | None = None) -> dict[str, Any] | None:
    """The data check alone (no analysis): the result when data is stale or unavailable, else None. Used when the
    newest candle was already processed, so a feed that goes quiet afterwards still shows as a data problem."""
    now = now or datetime.now(UTC)
    df = c.candles.load(c.settings.granularity, limit=_history(c))
    q = data_status(c, df, now)
    if q.status not in (DataStatus.UNAVAILABLE.value, DataStatus.STALE.value):
        return None
    state = DecisionState.DATA_UNAVAILABLE if q.status == DataStatus.UNAVAILABLE.value else DecisionState.DATA_STALE
    _record_state(c, state, q, None, df.index[-1].to_pydatetime() if len(df) else None, q.problems, now)
    return {"status": "data", "state": state.value, "data_status": q.status, "problems": q.problems, "decision": None}


AGREEMENT_GATE = True      # tests of the order path switch this off; the multi-source check decides in the app


def agreement_gate(c: Container, now: datetime) -> tuple[bool, str]:
    """New paper entries need a recent GREEN multi-source check (app/context/verification.py)."""
    if not AGREEMENT_GATE:
        return True, "agreement gate off"
    from app.context import verification
    return verification.entries_allowed(c.sessions, now=now)


def run_once(c: Container, now: datetime | None = None, quote: Quote | None = None,
             assumed: bool = True) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    g = c.settings.granularity
    df = c.candles.load(g, limit=_history(c))
    candle_time = df.index[-1].to_pydatetime() if len(df) else None
    q = data_status(c, df, now)
    if q.status in (DataStatus.UNAVAILABLE.value, DataStatus.STALE.value):
        state = DecisionState.DATA_UNAVAILABLE if q.status == DataStatus.UNAVAILABLE.value else DecisionState.DATA_STALE
        _record_state(c, state, q, None, candle_time, q.problems, now)
        log.warning("decision_blocked_by_data", state=state.value, problems=q.problems[:3])
        return {"status": "data", "state": state.value, "data_status": q.status, "problems": q.problems,
                "decision": None}
    if quote is None:
        quote, assumed = get_quote(c)
    proposal, opinions = c.signals.analyze(df, g, quote, now)
    with session_scope(c.sessions) as s:
        if JournalRepository(s).exists(proposal.proposal_id):
            return {"status": "already decided", "proposal_id": proposal.proposal_id}
        paused = Controls(s).paused()

    risk: RiskDecision | None = None
    order_result = None
    state, why = classify_no_trade(opinions) if not c.signals.is_trade(proposal) else (DecisionState.NO_TRADE_SETUP, [])
    if c.signals.is_trade(proposal):
        atr = next((o.facts.get("atr") for o in opinions if o.agent == "strategy"), None)
        last_close = (df.index[-1] + timedelta(seconds=g.seconds)).to_pydatetime() if len(df) else None
        ctx = risk_context(c, now, quote, assumed, last_close, float(atr) if atr is not None else None)
        risk = c.risk.check(proposal, ctx)
        if risk.approved and reconciliation_failed(c):
            risk = RiskDecision(approved=False, reasons=["last reconciliation found differences: no new orders"])
        if not risk.approved:
            state, why = DecisionState.NO_TRADE_RISK, list(risk.reasons)
        elif c.executor is None or quote is None or not q.paper_execution_allowed:
            # rules and risk passed, but no demo order: research mode, or only one data source to trust
            state = DecisionState.CANDIDATE_TRADE
            why = [q.message if q.single_source else "research mode: advice only" if c.executor is None
                   else "no price quote" if quote is None else q.message]
        elif not (agree := agreement_gate(c, now))[0]:
            # YELLOW or RED source agreement: monitoring only, no new demo entry
            state, why = DecisionState.CANDIDATE_TRADE, [agree[1]]
        else:
            order_result = place(c, proposal.proposal_id, risk, proposal, quote)
            if order_result.get("status") != OrderStatus.FILLED.value:
                risk = RiskDecision(approved=False, reasons=risk.reasons + [f"order not filled: "
                                                                            f"{order_result.get('reason')}"],
                                    client_order_id=risk.client_order_id)
                state, why = DecisionState.PAPER_TRADE_REJECTED, [str(order_result.get("reason"))]
            else:
                state, why = DecisionState.PAPER_TRADE_APPROVED, [f"filled at {order_result.get('fill_price')}"]
    if paused and state not in (DecisionState.PAPER_TRADE_APPROVED, DecisionState.DATA_STALE,
                                DecisionState.DATA_UNAVAILABLE):
        state, why = DecisionState.SYSTEM_PAUSED, ["paused from the dashboard: no new demo orders"] + why
    with session_scope(c.sessions) as s:
        JournalRepository(s).record(proposal, opinions, risk, c.settings.mode.value)
    _record_state(c, state, q, proposal.proposal_id, candle_time, why, now)
    if c.signals.is_trade(proposal):
        alert(c, proposal, risk, order_result, state)
    out = {"status": "decided", "proposal_id": proposal.proposal_id, "decision": proposal.decision.value,
           "state": state.value, "data_status": q.status, "single_source": q.single_source,
           "score": proposal.score, "risk": risk.model_dump() if risk else None, "order": order_result}
    log.info("decision", **{k: v for k, v in out.items() if k != "risk"},
             risk_reasons=risk.reasons if risk else [])
    return out


def alert(c: Container, proposal: Any, risk: RiskDecision | None, order: dict[str, Any] | None,
          state: DecisionState | None = None) -> None:
    """One phone alert per BUY/SELL proposal: the advice, its levels, and what the risk engine did with it."""
    side = proposal.decision.value
    levels = f"entry {proposal.entry:,.2f}, stop {proposal.stop_loss:,.2f}, target {proposal.take_profit:,.2f}"
    if order and order.get("status") == OrderStatus.FILLED.value:
        verdict = f"DEMO order filled at {order.get('fill_price'):,.2f}, {order.get('units'):g} oz"
    elif state is DecisionState.CANDIDATE_TRADE:
        verdict = f"risk check passed; candidate only, no demo order ({quality_service.SINGLE_SOURCE_MESSAGE})" \
            if c.secondary_name is None else "risk check passed; candidate only, no demo order"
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
