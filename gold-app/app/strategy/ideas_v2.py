"""Second round of strategy ideas (written 2026-12-09, AFTER the 6.7-year test rejected smc_strict_v1,
smc_balanced_v1 and ema_atr_benchmark_v1). Each one is a new, separately versioned hypothesis, fixed in code before
it is run; none of them is a tweak of a rejected strategy. They are judged on the same 6.7 years, costs, risk limits
and news rule as the first round, on their own experiment (config/experiment_v2.yaml), with the holdout still sealed.

1. asia_range_breakout_v1: gold's Asian session is usually quiet, and London often breaks that range. Trade the
   first close outside the Asian range during the London morning, once a day.
2. trend_pullback_v1: buy dips inside an established trend (and sell rallies in a downtrend), instead of buying
   crosses that arrive late.
3. donchian_momentum_v1: multi-day momentum, the best documented effect in commodity futures. Follow a close beyond
   the previous 120 candles' range, with a wide stop and target and a long holding time.

Every rule uses only candles that have already closed (value at bar t uses bars 0..t); fills are the engine's
(next open). No strategy places an order.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from app.domain.enums import Decision, Granularity
from app.indicators.technical import ema, rsi
from app.indicators.volatility import atr
from app.risk.news_blackout import NewsBlackout

COLUMNS = ["decision", "entry", "stop", "target", "atr"]


def _out(df: pd.DataFrame, buy: np.ndarray, sell: np.ndarray, stop: np.ndarray, target: np.ndarray,
         a: pd.Series) -> pd.DataFrame:
    close = df["close"]
    trade = buy | sell
    dec = np.where(buy, Decision.BUY.value, np.where(sell, Decision.SELL.value, Decision.NO_TRADE.value))
    return pd.DataFrame({"decision": dec, "entry": close.where(trade),
                         "stop": np.where(trade, stop, np.nan), "target": np.where(trade, target, np.nan),
                         "atr": a}, index=df.index)


# --- 1. Asian range -> London breakout ---------------------------------------------------------------------------
class AsiaRangeParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    range_start_utc: int = 0           # Asian range: candles starting 00:00 ...
    range_end_utc: int = 7             # ... up to (not including) 07:00 UTC
    trade_end_utc: int = 12            # a breakout candle must CLOSE by 12:00 UTC (London morning)
    min_range_coverage: float = 0.8    # share of the range's candles that must be present, else no trade that day
    min_stop_atr: float = 1.0          # stop distance is at least this many ATRs of the setup timeframe
    reward_risk: float = 2.0
    max_hold_bars: int = 32            # 8 hours on M15
    atr_n: int = 14

    @property
    def warmup(self) -> int:
        return 60


def asia_range_breakout(df: pd.DataFrame, htf: pd.DataFrame, g: Granularity, htf_g: Granularity,
                        p: AsiaRangeParams, blackout: NewsBlackout | None = None) -> pd.DataFrame:
    """Range = highest high / lowest low of the candles that START between range_start_utc and range_end_utc on the
    same UTC day (known once the last of them has closed). From range_end_utc, the first candle of the day that
    CLOSES above the range high (by trade_end_utc) is a BUY, below the low a SELL; only the first breakout of the
    day counts. Stop = the range midpoint, but at least min_stop_atr x ATR away; target reward_risk x the stop
    distance. Missing range candles (below min_range_coverage) = no trade that day."""
    a = atr(df, p.atr_n)
    n = len(df)
    buy, sell = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    stop, target = np.full(n, np.nan), np.full(n, np.nan)
    if n == 0 or g.seconds >= 86400:
        return _out(df, buy, sell, stop, target, a)
    idx = pd.DatetimeIndex(df.index)
    hour = (idx.hour + idx.minute / 60).to_numpy()
    close_hour = hour + g.seconds / 3600
    day = idx.normalize().to_numpy()
    h, lo, c = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    av = a.to_numpy(dtype=float)
    expected = (p.range_end_utc - p.range_start_utc) * 3600 / g.seconds
    in_range = (hour >= p.range_start_utc) & (close_hour <= p.range_end_utc)
    window = (hour >= p.range_end_utc) & (close_hour <= p.trade_end_utc)
    starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    ends = np.r_[starts[1:], n]
    for s, e in zip(starts, ends, strict=True):
        r = np.flatnonzero(in_range[s:e]) + s
        if len(r) < p.min_range_coverage * expected:
            continue
        hi, low = float(h[r].max()), float(lo[r].min())
        mid = (hi + low) / 2
        for i in np.flatnonzero(window[s:e]) + s:
            if np.isnan(av[i]):
                break
            side = 1.0 if c[i] > hi else -1.0 if c[i] < low else 0.0
            if side == 0.0:
                continue
            dist = max(abs(c[i] - mid), p.min_stop_atr * av[i])
            (buy if side > 0 else sell)[i] = True
            stop[i], target[i] = c[i] - side * dist, c[i] + side * dist * p.reward_risk
            break                                       # first breakout of the day only
    return _out(df, buy, sell, stop, target, a)


# --- 2. trend pullback ---------------------------------------------------------------------------------------------
class PullbackParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    trend: int = 200
    mid: int = 50
    rsi_n: int = 14
    rsi_dip: float = 40.0              # long: RSI recovers back above 40 (short: falls back below 60)
    stop_atr: float = 2.0
    reward_risk: float = 3.0
    max_hold_bars: int = 120           # 5 days on H1

    @property
    def warmup(self) -> int:
        return self.trend + 20


def trend_pullback(df: pd.DataFrame, htf: pd.DataFrame, g: Granularity, htf_g: Granularity, p: PullbackParams,
                   blackout: NewsBlackout | None = None) -> pd.DataFrame:
    """Uptrend = 50 EMA above 200 EMA and close above the 200 EMA. BUY when RSI crosses back above rsi_dip (it was
    below on the previous candle) in an uptrend; SELL mirrored (RSI crosses back below 100 - rsi_dip in a
    downtrend). Stop stop_atr x ATR, target reward_risk x that distance."""
    c = df["close"]
    t, m, r, a = ema(c, p.trend), ema(c, p.mid), rsi(c, p.rsi_n), atr(df)
    up = (m > t) & (c > t)
    dn = (m < t) & (c < t)
    buy = (up & (r > p.rsi_dip) & (r.shift(1) <= p.rsi_dip) & a.notna()).to_numpy()
    sell = (dn & (r < 100 - p.rsi_dip) & (r.shift(1) >= 100 - p.rsi_dip) & a.notna()).to_numpy()
    sign = np.where(buy, 1.0, -1.0)
    d = (p.stop_atr * a).to_numpy()
    cv = c.to_numpy(dtype=float)
    return _out(df, buy, sell, cv - sign * d, cv + sign * d * p.reward_risk, a)


# --- 3. multi-day Donchian momentum ----------------------------------------------------------------------------------
class MomentumParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    channel: int = 120                 # about 5 trading days on H1
    stop_atr: float = 3.0
    reward_risk: float = 3.0
    max_hold_bars: int = 240           # about 10 trading days on H1

    @property
    def warmup(self) -> int:
        return self.channel + 20


def donchian_momentum(df: pd.DataFrame, htf: pd.DataFrame, g: Granularity, htf_g: Granularity, p: MomentumParams,
                      blackout: NewsBlackout | None = None) -> pd.DataFrame:
    """BUY on the first close above the highest high of the previous `channel` candles (the previous close was not
    above its own channel); SELL mirrored. No trend or session filter. Stop stop_atr x ATR, target reward_risk x
    that distance."""
    c = df["close"]
    upper = df["high"].rolling(p.channel).max().shift(1)
    lower = df["low"].rolling(p.channel).min().shift(1)
    a = atr(df)
    above, below = c > upper, c < lower
    buy = (above & ~above.shift(1, fill_value=False) & a.notna()).to_numpy()
    sell = (below & ~below.shift(1, fill_value=False) & a.notna()).to_numpy()
    sign = np.where(buy, 1.0, -1.0)
    d = (p.stop_atr * a).to_numpy()
    cv = c.to_numpy(dtype=float)
    return _out(df, buy, sell, cv - sign * d, cv + sign * d * p.reward_risk, a)


IDEAS: dict[str, tuple[Any, Any]] = {
    "asia_range_breakout_v1": (asia_range_breakout, AsiaRangeParams()),
    "trend_pullback_v1": (trend_pullback, PullbackParams()),
    "donchian_momentum_v1": (donchian_momentum, MomentumParams()),
}
