"""Pydantic v2 schemas: the only shapes that move between layers.

Every model forbids unknown fields. A TradeProposal can only reach the risk engine as a validated object, so a
sentence from an AI ("buy gold now, it's going up") can never become an order: see ``parse_ai_proposal``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.domain.enums import Decision, ExitReason, Granularity, OrderStatus, PositionStatus, Regime, Side
from app.domain.errors import OrderRejectedError

Price = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


def utcnow() -> datetime:
    return datetime.now(UTC)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class Candle(Strict):
    time: datetime
    open: Price
    high: Price
    low: Price
    close: Price
    volume: float = Field(default=0.0, ge=0)
    complete: bool = True

    @model_validator(mode="after")
    def _ohlc(self) -> Candle:
        if not (self.low <= min(self.open, self.close) and self.high >= max(self.open, self.close)):
            raise ValueError("high/low do not contain open and close")
        return self


class Quote(Strict):
    instrument: Literal["XAU_USD"] = "XAU_USD"
    time: datetime
    bid: Price
    ask: Price

    @model_validator(mode="after")
    def _crossed(self) -> Quote:
        if self.ask < self.bid:
            raise ValueError("ask below bid")
        return self

    @property
    def spread(self) -> float:
        return self.ask - self.bid

    @property
    def mid(self) -> float:
        return (self.ask + self.bid) / 2


class AgentOpinion(Strict):
    agent: str
    stance: Literal["BUY", "SELL", "NEUTRAL"]
    score: float = Field(ge=-1, le=1, description="-1 strongly sell ... +1 strongly buy")
    reasons: list[str] = Field(default_factory=list)
    veto: bool = False                                   # a veto forces NO_TRADE
    facts: dict[str, float | str | None] = Field(default_factory=dict)


class TradeProposal(Strict):
    """What the signal engine proposes. NO_TRADE is a full, valid answer."""

    proposal_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    instrument: Literal["XAU_USD"] = "XAU_USD"
    granularity: Granularity
    decision: Decision
    entry: Price | None = None
    stop_loss: Price | None = None
    take_profit: Price | None = None
    score: Unit = 0.0                                    # agreement between agents, not a probability of profit
    strategy: str = Field(min_length=1, max_length=64)
    regime: Regime = Regime.UNKNOWN
    rationale: list[str] = Field(default_factory=list, max_length=40)
    data_time: datetime                                   # close time of the candle it was decided on
    created_at: datetime = Field(default_factory=utcnow)

    @field_validator("data_time", "created_at")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("timestamps must carry a time zone")
        return v

    @model_validator(mode="after")
    def _geometry(self) -> TradeProposal:
        if self.decision is Decision.NO_TRADE:
            return self
        if self.entry is None or self.stop_loss is None or self.take_profit is None:
            raise ValueError("a BUY or SELL needs entry, stop_loss and take_profit")
        sign = 1 if self.decision is Decision.BUY else -1
        if not (sign * (self.entry - self.stop_loss) > 0 and sign * (self.take_profit - self.entry) > 0):
            raise ValueError(f"{self.decision}: stop and target are on the wrong side of the entry")
        return self

    @property
    def side(self) -> Side | None:
        return None if self.decision is Decision.NO_TRADE else Side(self.decision.value)

    @property
    def stop_distance(self) -> float:
        return abs((self.entry or 0) - (self.stop_loss or 0))

    @property
    def reward_risk(self) -> float:
        d = self.stop_distance
        return abs((self.take_profit or 0) - (self.entry or 0)) / d if d else 0.0


class RiskDecision(Strict):
    approved: bool
    reasons: list[str]                                    # every failed rule, or what was checked when approved
    units: float = Field(default=0.0, ge=0)
    risk_usd: float = Field(default=0.0, ge=0)
    client_order_id: str | None = None


class OrderRequest(Strict):
    client_order_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    proposal_id: str
    instrument: Literal["XAU_USD"] = "XAU_USD"
    side: Side
    units: float = Field(gt=0, allow_inf_nan=False)
    expected_price: Price
    stop_loss: Price                                      # required: no order without a protective stop
    take_profit: Price | None = None

    @model_validator(mode="after")
    def _stop_side(self) -> OrderRequest:
        if self.side.sign * (self.expected_price - self.stop_loss) <= 0:
            raise ValueError("the stop-loss must be below a BUY and above a SELL")
        if self.take_profit is not None and self.side.sign * (self.take_profit - self.expected_price) <= 0:
            raise ValueError("the take-profit must be above a BUY and below a SELL")
        return self


class OrderResult(Strict):
    client_order_id: str
    status: OrderStatus
    broker_order_id: str | None = None
    fill_price: float | None = None
    units: float = 0.0
    time: datetime = Field(default_factory=utcnow)
    reason: str = ""


class PositionView(Strict):
    position_id: str
    client_order_id: str
    side: Side
    units: float
    entry_price: float
    stop_loss: float
    take_profit: float | None
    opened_at: datetime
    status: PositionStatus = PositionStatus.OPEN
    exit_price: float | None = None
    exit_reason: ExitReason | None = None
    closed_at: datetime | None = None
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0


def parse_ai_proposal(text: str) -> TradeProposal:
    """The only door from an AI's output to the trading pipeline: strict JSON matching TradeProposal.

    Natural language, extra fields, missing stops or wrong-side stops are all rejected. Passing this is still
    not enough to trade: the deterministic risk engine checks the proposal again.
    """
    try:
        data = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise OrderRejectedError(["AI output is not JSON: free text can never place an order"]) from exc
    if not isinstance(data, dict):
        raise OrderRejectedError(["AI output must be one JSON object"])
    try:
        return TradeProposal.model_validate(data)
    except ValidationError as exc:
        raise OrderRejectedError([f"AI proposal failed validation: {e['loc']}: {e['msg']}" for e in exc.errors()]) \
            from exc
