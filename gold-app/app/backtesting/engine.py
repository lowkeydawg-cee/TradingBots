"""Bar-by-bar backtest of the gold strategy, after costs.

- A decision is made on a candle's CLOSE and filled at the NEXT candle's open (never the signal candle's price).
- Entry pays half the spread plus slippage; exits pay half the spread. Stops that are gapped through fill at the
  open, not at the stop. If one candle touches both stop and target, the stop counts (the cautious choice) and the
  trade is flagged `ambiguous` (OHLC bars cannot tell which level was reached first).
- `spread_by_bar` (optional): a round-trip spread per candle in dollars (spread widening at rollover, Asia, news,
  or a measured bid/ask spread). Without it the constant `Costs.spread_usd` applies. Mid prices plus a spread model
  are an ASSUMPTION about executable prices, labelled as such in every report.
- One position at a time, sized like the live risk engine: a fixed dollar risk at the stop, rounded down.
- mode="strategy" uses the vectorized breakout rules (fast). mode="pipeline" runs the full SignalEngine (all
  agents and the reviewer) on a rolling window for every candle: slower, but exactly the live decision path.
Large histories are processed in one pass over numpy arrays; memory stays small (a few MB for 10 years daily).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd

from app.backtesting.metrics import compute
from app.domain.enums import Decision, Granularity
from app.risk.limits import Instrument, RiskLimits
from app.strategy.gold_breakout import BreakoutParams, signals


@dataclass(frozen=True)
class Costs:
    spread_usd: float = 0.35          # per ounce, round trip (half on entry, half on exit)
    slippage_usd: float = 0.10        # per ounce, on entry and on stops
    commission_usd: float = 0.0       # per ounce, round trip (charged at exit)
    financing_usd_per_day: float = 0.0    # per ounce per calendar day held (overnight financing / swap)

    def scaled(self, k: float) -> Costs:
        return Costs(self.spread_usd * k, self.slippage_usd * k, self.commission_usd * k,
                     self.financing_usd_per_day * k)

    def fees(self, units: float, entry_time: pd.Timestamp, exit_time: pd.Timestamp) -> float:
        """Commission plus financing for one trade, in dollars (0 with the default costs)."""
        if not (self.commission_usd or self.financing_usd_per_day):
            return 0.0
        days = max(0.0, (exit_time - entry_time).total_seconds() / 86_400)
        return units * (self.commission_usd + self.financing_usd_per_day * days)


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    metrics: dict[str, float | int | str | None]
    decisions: pd.DataFrame = field(default_factory=pd.DataFrame)


TRADE_COLUMNS = ["signal_time", "entry_time", "exit_time", "side", "units", "entry", "exit", "stop", "target",
                 "pnl", "r", "exit_reason", "bars", "mfe_r", "ambiguous"]


class HoldRule(Protocol):
    @property
    def max_hold_bars(self) -> int: ...


def decisions_strategy(df: pd.DataFrame, p: BreakoutParams) -> pd.DataFrame:
    return signals(df, p)[["decision", "entry", "stop", "target", "atr"]]


def decisions_pipeline(df: pd.DataFrame, granularity: Granularity, p: BreakoutParams, limits: RiskLimits,
                       window: int | None = None) -> pd.DataFrame:
    """The live SignalEngine, run candle by candle on the last `window` candles (no blackout calendar)."""
    from app.risk.news_blackout import NewsBlackout
    from app.strategy.signal_engine import SignalEngine

    engine = SignalEngine(limits.model_copy(update={"max_candle_age_bars": 1e9}), NewsBlackout([], []), p)
    window = window or p.warmup + 60
    rows: list[tuple[Any, ...]] = []
    step = pd.Timedelta(seconds=granularity.seconds)
    for i in range(len(df)):
        if i + 1 < p.warmup:
            rows.append((Decision.NO_TRADE.value, np.nan, np.nan, np.nan, np.nan))
            continue
        part = df.iloc[max(0, i + 1 - window):i + 1]
        now = (part.index[-1] + step).to_pydatetime()
        prop, ops = engine.analyze(part, granularity, None, now)
        atr_ = next((o.facts.get("atr") for o in ops if o.agent == "strategy"), None)
        rows.append((prop.decision.value, prop.entry, prop.stop_loss, prop.take_profit, atr_))
    return pd.DataFrame(rows, index=df.index, columns=["decision", "entry", "stop", "target", "atr"])


def run_backtest(df: pd.DataFrame, granularity: Granularity, limits: RiskLimits, instrument: Instrument,
                 p: HoldRule = BreakoutParams(), costs: Costs = Costs(), starting_balance: float = 10_000.0,
                 mode: Literal["strategy", "pipeline"] = "strategy",
                 decisions: pd.DataFrame | None = None, spread_by_bar: np.ndarray | None = None) -> BacktestResult:
    if decisions is None:
        if not isinstance(p, BreakoutParams):
            raise TypeError("pass `decisions` for strategies other than the breakout")
        decisions = (decisions_strategy(df, p) if mode == "strategy"
                     else decisions_pipeline(df, granularity, p, limits))
    o, h, lo, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    dec = decisions["decision"].to_numpy()
    d_stop, d_target, d_atr = (decisions[k].to_numpy(dtype=float) for k in ("stop", "target", "atr"))
    idx = df.index
    halves = (np.full(len(df), costs.spread_usd / 2) if spread_by_bar is None
              else np.asarray(spread_by_bar, dtype=float) / 2)
    if len(halves) != len(df):
        raise ValueError("spread_by_bar must have one value per candle")
    step = 10 ** -instrument.units_precision
    trades: list[tuple] = []
    equity = np.full(len(df), starting_balance, dtype=float)
    balance = starting_balance
    pos: dict | None = None
    day_trades: dict[object, int] = {}
    streak, last_loss_i = 0, -10**9                 # same losing-streak pause as the live risk engine

    def _count(pnl: float, i: int) -> None:
        nonlocal streak, last_loss_i
        if pnl > 0:
            streak = 0
        else:
            streak, last_loss_i = streak + 1, i
    for i in range(len(df)):
        # 1. manage the open position on this candle
        if pos is not None:
            s = pos["sign"]
            fav = (h[i] - pos["entry"]) if s > 0 else (pos["entry"] - lo[i])
            pos["mfe"] = max(pos["mfe"], fav / pos["dist"])
            exit_price, reason, amb = None, "", False
            half = halves[i]
            gap_stop = (o[i] <= pos["stop"]) if s > 0 else (o[i] >= pos["stop"])
            if gap_stop:
                exit_price, reason = o[i] - s * costs.slippage_usd, "STOP"
            elif (lo[i] <= pos["stop"]) if s > 0 else (h[i] >= pos["stop"]):
                exit_price, reason = pos["stop"] - s * costs.slippage_usd, "STOP"
                amb = bool((h[i] >= pos["target"]) if s > 0 else (lo[i] <= pos["target"]))
            elif (h[i] >= pos["target"]) if s > 0 else (lo[i] <= pos["target"]):
                exit_price, reason = pos["target"], "TARGET"
            elif i - pos["i"] + 1 >= p.max_hold_bars:
                exit_price, reason = c[i], "TIME"
            elif i == len(df) - 1:
                exit_price, reason = c[i], "END_OF_TEST"
            if exit_price is not None:
                exit_price -= s * half
                pnl = round(s * (exit_price - pos["entry"]) * pos["units"]
                            - costs.fees(pos["units"], idx[pos["i"]], idx[i]), 2)
                balance += pnl
                _count(pnl, i)
                trades.append((pos["signal_time"], idx[pos["i"]], idx[i], "BUY" if s > 0 else "SELL", pos["units"],
                               pos["entry"], exit_price, pos["stop"], pos["target"], pnl,
                               pnl / pos["risk"] if pos["risk"] else 0.0, reason, i - pos["i"] + 1,
                               round(pos["mfe"], 3), amb))
                pos = None
        # 2. enter on this candle's open if the previous candle closed with a signal
        if pos is None and i > 0 and i < len(df) - 1 and dec[i - 1] in (Decision.BUY.value, Decision.SELL.value):
            s = 1.0 if dec[i - 1] == Decision.BUY.value else -1.0
            day = idx[i].tz_convert(UTC).date()
            stop, target, a = d_stop[i - 1], d_target[i - 1], d_atr[i - 1]
            half = halves[i]
            entry = o[i] + s * (half + costs.slippage_usd)
            dist = s * (entry - stop)
            ok = (math.isfinite(stop) and math.isfinite(target) and dist > 0 and s * (target - entry) > 0
                  and day_trades.get(day, 0) < limits.max_trades_per_day
                  and not (streak >= limits.max_losing_streak and i - last_loss_i <= limits.streak_cooldown_bars))
            if ok and math.isfinite(a) and a > 0:
                ok = limits.min_stop_atr <= dist / a <= limits.max_stop_atr
            if ok:
                ok = s * (target - entry) / dist >= limits.min_reward_risk * 0.8   # gap may shave the planned R
            if ok:
                units = min(math.floor(limits.risk_per_trade_usd / (dist + half) / step) * step, limits.max_units)
                units = min(units, math.floor(limits.max_notional_usd / entry / step) * step)
                units = round(units, instrument.units_precision)
                if units >= max(limits.min_units, instrument.min_units):
                    pos = {"sign": s, "i": i, "entry": entry, "stop": stop, "target": target, "units": units,
                           "risk": units * (dist + half), "signal_time": idx[i - 1], "dist": dist,
                           "mfe": max(0.0, ((h[i] - entry) if s > 0 else (entry - lo[i])) / dist)}
                    day_trades[day] = day_trades.get(day, 0) + 1
                    # a stop or target can be hit on the entry candle itself: check it now
                    if (lo[i] <= stop) if s > 0 else (h[i] >= stop):
                        exit_price = stop - s * (costs.slippage_usd + half)
                        pnl = round(s * (exit_price - entry) * units - costs.fees(units, idx[i], idx[i]), 2)
                        balance += pnl
                        _count(pnl, i)
                        trades.append((idx[i - 1], idx[i], idx[i], "BUY" if s > 0 else "SELL", units, entry,
                                       exit_price, stop, target, pnl, pnl / pos["risk"], "STOP", 1,
                                       round(pos["mfe"], 3),
                                       bool((h[i] >= target) if s > 0 else (lo[i] <= target))))
                        pos = None
        mark = 0.0 if pos is None else pos["sign"] * (c[i] - pos["entry"]) * pos["units"]
        equity[i] = balance + mark
    tdf = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    eq = pd.Series(equity, index=idx, name="equity")
    return BacktestResult(tdf, eq, compute(tdf, eq, starting_balance), decisions)
