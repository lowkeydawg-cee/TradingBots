"""Market regime per candle: trend up, trend down, range or too volatile. Backward-looking only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.domain.enums import Regime
from app.indicators.technical import adx, ema
from app.indicators.volatility import atr, percentile_rank


def regimes(df: pd.DataFrame, fast: int = 50, slow: int = 200, adx_min: float = 18.0,
            volatile_pct: float = 0.97) -> pd.Series:
    close = df["close"]
    e_fast, e_slow, strength = ema(close, fast), ema(close, slow), adx(df)
    vol_rank = percentile_rank(atr(df) / close, 250)
    out = np.where(vol_rank > volatile_pct, Regime.VOLATILE.value,
                   np.where((close > e_slow) & (e_fast > e_slow) & (strength >= adx_min), Regime.TREND_UP.value,
                            np.where((close < e_slow) & (e_fast < e_slow) & (strength >= adx_min),
                                     Regime.TREND_DOWN.value, Regime.RANGE.value)))
    s = pd.Series(out, index=df.index, dtype=object)
    return s.where(e_slow.notna() & strength.notna(), Regime.UNKNOWN.value)


def current(df: pd.DataFrame) -> Regime:
    return Regime(regimes(df).iloc[-1]) if len(df) else Regime.UNKNOWN
