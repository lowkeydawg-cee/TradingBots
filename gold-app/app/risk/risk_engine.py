"""The deterministic risk engine. Every proposal passes here; nothing else can approve an order.

It checks every rule and reports every one that fails (not only the first), so the journal says exactly why a
proposal was refused. Approval returns the position size and the idempotent client order id.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from app.domain.enums import Decision, Granularity, TradingMode
from app.domain.errors import OrderRejectedError
from app.domain.schemas import Quote, RiskDecision, TradeProposal
from app.execution.idempotency import client_order_id
from app.risk.limits import Instrument, RiskLimits
from app.risk.news_blackout import NewsBlackout
from app.risk.position_sizing import size_units


@dataclass(frozen=True)
class RiskContext:
    """Everything the engine needs about the world right now. Built fresh for every check."""

    now: datetime
    mode: TradingMode
    demo_confirmed: bool
    trading_enabled: bool                     # the kill switch: False blocks every new order
    quote: Quote | None
    quote_is_assumed: bool                    # True when the spread is the configured assumption, not a real quote
    last_candle_close: datetime | None
    granularity: Granularity
    atr: float | None
    open_positions: int
    trades_today: int
    pnl_today: float                          # realized + unrealized, demo dollars, since 00:00 UTC
    losing_streak: int = 0                    # losing demo trades in a row, newest first
    last_loss_at: datetime | None = None      # when the newest of those losses closed
    paused_by_user: bool = False              # the dashboard's "pause new orders" switch


class RiskEngine:
    def __init__(self, limits: RiskLimits, instrument: Instrument, blackout: NewsBlackout) -> None:
        self.limits, self.instrument, self.blackout = limits, instrument, blackout

    def streak_pause_until(self, ctx: RiskContext) -> datetime | None:
        """End of the losing-streak pause, or None when not paused."""
        L = self.limits
        if ctx.losing_streak < L.max_losing_streak or ctx.last_loss_at is None:
            return None
        end = ctx.last_loss_at + timedelta(seconds=L.streak_cooldown_bars * ctx.granularity.seconds)
        return end if ctx.now < end else None

    def check(self, p: TradeProposal, ctx: RiskContext) -> RiskDecision:
        L = self.limits
        if p.decision is Decision.NO_TRADE:
            return RiskDecision(approved=False, reasons=["NO_TRADE: nothing to place"])
        fails: list[str] = []

        # 1. mode, demo confirmation and the kill switch
        if ctx.mode is not TradingMode.PAPER:
            fails.append(f"mode is {ctx.mode.value}: orders only run in paper mode")
        if not ctx.demo_confirmed:
            fails.append("DEMO_TRADING is not exactly true")
        if not ctx.trading_enabled:
            fails.append("kill switch: TRADING_ENABLED=false")
        if ctx.paused_by_user:
            fails.append("new orders paused from the dashboard")
        pause_end = self.streak_pause_until(ctx)
        if pause_end is not None:
            fails.append(f"paused after {ctx.losing_streak} losses in a row, until {pause_end:%Y-%m-%d %H:%M} UTC")

        # 2. account limits
        if ctx.pnl_today <= -L.max_daily_loss_usd:
            fails.append(f"daily loss limit reached: ${ctx.pnl_today:,.2f} today (limit -${L.max_daily_loss_usd:,.0f})")
        elif ctx.pnl_today - L.risk_per_trade_usd < -L.max_daily_loss_usd:
            fails.append("one more full loss would break the daily loss limit")
        if ctx.trades_today >= L.max_trades_per_day:
            fails.append(f"{ctx.trades_today} trades today (limit {L.max_trades_per_day})")
        if ctx.open_positions >= L.max_open_positions:
            fails.append(f"{ctx.open_positions} position(s) open (limit {L.max_open_positions})")

        # 3. market data freshness and spread
        spread = self.instrument.assumed_spread_usd
        if ctx.quote is None:
            fails.append("no price available")
        else:
            age = (ctx.now - ctx.quote.time).total_seconds()
            if age > L.max_quote_age_seconds or age < -5:
                fails.append(f"price is stale: {age:,.0f}s old (limit {L.max_quote_age_seconds:,.0f}s)")
            spread = ctx.quote.spread if not ctx.quote_is_assumed else max(ctx.quote.spread, spread)
            if spread > L.max_spread_usd:
                fails.append(f"spread ${spread:.2f} wider than ${L.max_spread_usd:.2f}")
        if ctx.last_candle_close is None:
            fails.append("no closed candle")
        else:
            bars = (ctx.now - ctx.last_candle_close).total_seconds() / ctx.granularity.seconds
            if bars > L.max_candle_age_bars:
                fails.append(f"newest candle is {bars:.1f} bars old (limit {L.max_candle_age_bars:g})")
        if ctx.last_candle_close is not None and p.data_time != ctx.last_candle_close:
            fails.append("the proposal was made on an older candle than the newest one")

        # 4. news blackout
        window = self.blackout.active(ctx.now)
        if window is not None:
            fails.append(f"news blackout: {window.name} until {window.end:%H:%M} UTC")

        # 5. the trade itself: stop present and sane, reward/risk, score, size
        if p.stop_loss is None or p.entry is None or p.take_profit is None:
            fails.append("no protective stop-loss")
        else:
            if ctx.atr is None or not math.isfinite(ctx.atr) or ctx.atr <= 0:
                fails.append("ATR unavailable: cannot judge the stop distance")
            else:
                in_atr = p.stop_distance / ctx.atr
                if in_atr < L.min_stop_atr:
                    fails.append(f"stop only {in_atr:.2f} ATR away (minimum {L.min_stop_atr:g})")
                if in_atr > L.max_stop_atr:
                    fails.append(f"stop {in_atr:.2f} ATR away (maximum {L.max_stop_atr:g})")
            if p.reward_risk < L.min_reward_risk:
                fails.append(f"reward/risk {p.reward_risk:.2f} below {L.min_reward_risk:g}")
            if ctx.quote is not None and p.side is not None:
                fill = ctx.quote.ask if p.side.sign > 0 else ctx.quote.bid
                if p.side.sign * (fill - p.stop_loss) <= 0:
                    fails.append("price has already gone through the stop")
        if p.score < L.min_score:
            fails.append(f"score {p.score:.2f} below {L.min_score:.2f}")

        units = 0.0
        if p.entry is not None and p.stop_loss is not None:
            try:
                units = size_units(p.entry, p.stop_loss, L.risk_per_trade_usd, L, self.instrument, spread)
            except OrderRejectedError as exc:
                fails.extend(exc.reasons)
        if fails:
            return RiskDecision(approved=False, reasons=fails)
        risk_usd = round(units * (p.stop_distance + spread), 2)
        return RiskDecision(approved=True, units=units, risk_usd=risk_usd, client_order_id=client_order_id(p),
                            reasons=[f"approved: {units:g} oz, ${risk_usd:,.2f} at risk, reward/risk "
                                     f"{p.reward_risk:.2f}, spread ${spread:.2f}"])
