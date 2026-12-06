"""Gold breakout: trade a close outside the prior N-candle range, in the direction of the long trend.

Rules (fixed before testing; the walk-forward test may only choose between a few preset variants):
- BUY when the candle closes above the highest high of the previous `channel` candles, the regime is TREND_UP
  and the market is not in the top few percent of its volatility history;
- SELL is the mirror image (close below the prior range, TREND_DOWN);
- stop = entry -/+ `stop_atr` x ATR, target = entry +/- `reward_risk` x stop distance;
- otherwise NO_TRADE.

The same vectorized function feeds the backtest and the live signal, so what is tested is what runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.domain.enums import Decision, Regime
from app.indicators.support_resistance import donchian
from app.indicators.volatility import atr
from app.strategy.regime import regimes

NAME = "gold_breakout_v1"


class BreakoutParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    channel: int = Field(default=20, ge=5, le=200)
    atr_n: int = Field(default=14, ge=5, le=100)
    stop_atr: float = Field(default=2.0, gt=0, le=10)
    reward_risk: float = Field(default=2.0, gt=0, le=10)
    trend_fast: int = Field(default=50, ge=5)
    trend_slow: int = Field(default=200, ge=20)
    adx_min: float = Field(default=18.0, ge=0, le=60)
    max_hold_bars: int = Field(default=30, ge=1)

    @property
    def warmup(self) -> int:
        return max(self.trend_slow, self.channel, self.atr_n) + 50


def signals(df: pd.DataFrame, p: BreakoutParams = BreakoutParams()) -> pd.DataFrame:
    """One row per candle: decision, entry, stop, target, atr, regime, channel bounds. Uses only data up to and
    including that candle's close."""
    close = df["close"]
    ch = donchian(df, p.channel)
    a = atr(df, p.atr_n)
    reg = regimes(df, p.trend_fast, p.trend_slow, p.adx_min)
    buy = (close > ch["upper"]) & (reg == Regime.TREND_UP.value) & a.notna()
    sell = (close < ch["lower"]) & (reg == Regime.TREND_DOWN.value) & a.notna()
    decision = np.where(buy, Decision.BUY.value, np.where(sell, Decision.SELL.value, Decision.NO_TRADE.value))
    sign = np.where(buy, 1.0, np.where(sell, -1.0, np.nan))
    stop = close - sign * p.stop_atr * a
    target = close + sign * p.stop_atr * a * p.reward_risk
    return pd.DataFrame({"decision": decision, "entry": close.where(buy | sell), "stop": stop, "target": target,
                         "atr": a, "regime": reg, "upper": ch["upper"], "lower": ch["lower"]}, index=df.index)


def explain(row: pd.Series, p: BreakoutParams) -> list[str]:
    d = row["decision"]
    if d == Decision.BUY.value:
        return [f"closed {row['entry']:,.2f} above the {p.channel}-candle high {row['upper']:,.2f}",
                f"regime {row['regime']}", f"stop {p.stop_atr:g} ATR below ({row['stop']:,.2f}), "
                f"target {p.reward_risk:g}x the risk ({row['target']:,.2f})"]
    if d == Decision.SELL.value:
        return [f"closed {row['entry']:,.2f} below the {p.channel}-candle low {row['lower']:,.2f}",
                f"regime {row['regime']}", f"stop {p.stop_atr:g} ATR above ({row['stop']:,.2f}), "
                f"target {p.reward_risk:g}x the risk ({row['target']:,.2f})"]
    why = [f"regime {row['regime']}"]
    if pd.notna(row["upper"]):
        why.append(f"no close outside the {p.channel}-candle range {row['lower']:,.2f} to {row['upper']:,.2f}"
                   if row["lower"] <= row.get("close", row["lower"]) <= row["upper"] else
                   "breakout against the long trend, or the market is too volatile")
    return why
