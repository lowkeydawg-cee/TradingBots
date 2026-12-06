"""Risk limits and instrument facts, loaded from config/*.yaml into strict models."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.domain.errors import ConfigurationError


class RiskLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    risk_per_trade_usd: float = Field(gt=0)
    max_daily_loss_usd: float = Field(gt=0)
    max_trades_per_day: int = Field(ge=1)
    max_open_positions: int = Field(ge=1)
    max_spread_usd: float = Field(gt=0)
    max_quote_age_seconds: float = Field(gt=0)
    max_candle_age_bars: float = Field(gt=0)
    min_reward_risk: float = Field(gt=0)
    min_stop_atr: float = Field(ge=0)
    max_stop_atr: float = Field(gt=0)
    min_units: float = Field(gt=0)
    max_units: float = Field(gt=0)
    max_notional_usd: float = Field(gt=0)
    min_score: float = Field(ge=0, le=1)
    max_losing_streak: int = Field(default=4, ge=1)       # losses in a row that pause new orders
    streak_cooldown_bars: float = Field(default=6, ge=0)   # candles to wait after that last loss

    @model_validator(mode="after")
    def _order(self) -> RiskLimits:
        if self.min_units > self.max_units or self.min_stop_atr >= self.max_stop_atr:
            raise ValueError("min must be below max")
        if self.risk_per_trade_usd > self.max_daily_loss_usd:
            raise ValueError("one trade may not risk more than the daily loss limit")
        return self


class Instrument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    unit: str
    usd_per_unit_per_dollar: float = Field(gt=0)
    price_precision: int = Field(ge=0, le=6)
    units_precision: int = Field(ge=0, le=6)
    min_units: float = Field(gt=0)
    assumed_spread_usd: float = Field(ge=0)
    yahoo_symbol: str
    oanda_symbol: str


def _read(path: Path) -> dict:
    try:
        data = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"{path} must be a mapping")
    return data


def load_limits(path: Path) -> RiskLimits:
    try:
        return RiskLimits.model_validate(_read(path))
    except ValueError as exc:
        raise ConfigurationError(f"{path}: {exc}") from exc


def load_instrument(path: Path, symbol: str = "XAU_USD") -> Instrument:
    data = _read(path)
    if symbol not in data:
        raise ConfigurationError(f"{path} has no {symbol}")
    try:
        return Instrument.model_validate(data[symbol])
    except ValueError as exc:
        raise ConfigurationError(f"{path}: {exc}") from exc
