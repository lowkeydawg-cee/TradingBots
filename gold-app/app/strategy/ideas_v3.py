"""Third round (written 2026-12-13, Saint's idea 8 in the flaws review): a second gold rule built for the market
momentum fails in. The momentum leader (donchian_momentum_v1) lost money in choppy, sideways gold (every year
2020-2023 on M30). regime_reversion_v1 trades ONLY when a regime filter says gold is ranging, and fades stretched
moves back to their average. Rules fixed here before any test; a failed result is recorded, never tuned.

Every value at bar t uses bars 0..t only; fills are the engine's (next open). No strategy places an order.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from app.domain.enums import Decision, Granularity
from app.indicators.volatility import atr
from app.risk.news_blackout import NewsBlackout
from app.strategy.ideas_v2 import MomentumParams, _out, donchian_momentum


class ReversionParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    er_n: int = 48                     # Kaufman efficiency ratio window
    er_max: float = 0.25               # below this = ranging (0 = back and forth, 1 = a clean trend)
    vol_lookback: int = 500            # ATR is compared with its median over this many candles
    vol_low: float = 0.6               # ... and must be between 0.6x and 1.6x of it (no dead market, no shock)
    vol_high: float = 1.6
    breakout_n: int = 120              # the momentum rule's channel
    breakout_quiet: int = 24           # no 120-candle breakout in the last 24 candles (never fight momentum)
    mean_n: int = 48                   # average and standard deviation window for the stretch (z-score)
    z_entry: float = 2.0               # BUY when z crosses back above -2 (SELL: back below +2)
    stop_atr: float = 1.5
    min_reward_risk: float = 0.8       # target (the average) must be at least 0.8x the stop distance
    no_entry_from_utc: int = 20        # no signal candles starting 20:00-23:59 UTC (rollover, thin market)
    max_hold_bars: int = 24
    atr_n: int = 14

    @property
    def warmup(self) -> int:
        return self.vol_lookback + self.atr_n


def efficiency_ratio(close: pd.Series, n: int) -> pd.Series:
    """|close_t - close_t-n| / sum of |close_i - close_i-1| over the same n steps (Kaufman)."""
    net = (close - close.shift(n)).abs()
    path = close.diff().abs().rolling(n).sum()
    return (net / path.replace(0.0, np.nan)).astype(float)


def regime_reversion(df: pd.DataFrame, htf: pd.DataFrame, g: Granularity, htf_g: Granularity, p: ReversionParams,
                     blackout: NewsBlackout | None = None) -> pd.DataFrame:
    """Ranging = efficiency ratio < er_max AND ATR between vol_low and vol_high x its rolling median AND no close
    beyond the previous breakout_n candles' range in the last breakout_quiet candles. In that regime: BUY when the
    z-score of the close (vs the mean_n average and standard deviation) crosses back above -z_entry after being at
    or below it; SELL mirrored. Target = the average at the signal, stop = stop_atr x ATR; skipped when the target is
    under min_reward_risk x the stop distance or the signal candle starts at/after no_entry_from_utc."""
    c = df["close"].astype(float)
    a = atr(df, p.atr_n)
    er = efficiency_ratio(c, p.er_n)
    vol = a / a.rolling(p.vol_lookback, min_periods=p.vol_lookback).median()
    upper = df["high"].rolling(p.breakout_n).max().shift(1)
    lower = df["low"].rolling(p.breakout_n).min().shift(1)
    brk = ((c > upper) | (c < lower)).astype(float)
    recent_brk = brk.rolling(p.breakout_quiet, min_periods=1).max() > 0
    ranging = (er < p.er_max) & (vol >= p.vol_low) & (vol <= p.vol_high) & ~recent_brk & upper.notna()
    mean = c.rolling(p.mean_n).mean()
    sd = c.rolling(p.mean_n).std(ddof=0)
    z = (c - mean) / sd.replace(0.0, np.nan)
    hours = pd.DatetimeIndex(df.index).hour.to_numpy()
    session_ok = hours < p.no_entry_from_utc if g.seconds < 86400 else np.ones(len(df), dtype=bool)
    buy_x = (z.shift(1) <= -p.z_entry) & (z > -p.z_entry)
    sell_x = (z.shift(1) >= p.z_entry) & (z < p.z_entry)
    d = (p.stop_atr * a).to_numpy(dtype=float)
    cv, mv = c.to_numpy(dtype=float), mean.to_numpy(dtype=float)
    room = np.abs(mv - cv) >= p.min_reward_risk * d
    base = (ranging & a.notna()).to_numpy() & session_ok & room
    buy = base & buy_x.to_numpy() & (mv > cv)
    sell = base & sell_x.to_numpy() & (mv < cv)
    sign = np.where(buy, 1.0, -1.0)
    return _out(df, buy, sell, cv - sign * d, mv, a)


# --- idea 5: the momentum leader with a sell filter -----------------------------------------------------------------
class SellFilterParams(MomentumParams):
    daily_sma: int = 50                # a SELL needs the last finished UTC day's close below its 50-day average


def last_day_below_average(df: pd.DataFrame, n: int) -> pd.Series:
    """True on each candle when the last FINISHED UTC day closed below the average of the last n daily closes.
    A day's close is the close of its last candle and is only used from the next UTC day on (no look-ahead).
    False while fewer than n days exist."""
    idx = pd.DatetimeIndex(df.index)
    daily = df["close"].astype(float).groupby(idx.normalize()).last()
    below = (daily < daily.rolling(n, min_periods=n).mean()).astype(float)
    known = below.shift(1)                              # today's candles only see yesterday's verdict
    return pd.Series(known.reindex(idx.normalize()).to_numpy() == 1.0, index=df.index)


def donchian_momentum_sell_filter(df: pd.DataFrame, htf: pd.DataFrame, g: Granularity, htf_g: Granularity,
                                  p: SellFilterParams, blackout: NewsBlackout | None = None) -> pd.DataFrame:
    """donchian_momentum_v1 unchanged for BUYs; a SELL is kept only when the daily trend is down (last finished
    day's close under its daily_sma-day average). Pre-registered 2026-12-13 and judged on forward days only."""
    out = donchian_momentum(df, htf, g, htf_g, p, blackout)
    drop = (out["decision"] == Decision.SELL.value).to_numpy() & ~last_day_below_average(df, p.daily_sma).to_numpy()
    out.loc[drop, "decision"] = Decision.NO_TRADE.value
    out.loc[drop, ["entry", "stop", "target"]] = np.nan
    return out


IDEAS: dict[str, tuple[Any, Any]] = {"regime_reversion_v1": (regime_reversion, ReversionParams()),
                                     "donchian_momentum_v2": (donchian_momentum_sell_filter, SellFilterParams())}
