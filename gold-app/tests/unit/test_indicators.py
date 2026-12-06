from __future__ import annotations

import numpy as np
import pandas as pd

from app.indicators.support_resistance import donchian, nearest, swing_levels
from app.indicators.technical import adx, ema, macd, rsi, sma
from app.indicators.volatility import atr, true_range


def test_sma_and_ema() -> None:
    x = pd.Series([1.0, 2, 3, 4, 5])
    assert sma(x, 3).iloc[-1] == 4.0
    assert np.isnan(sma(x, 3).iloc[1])
    assert 3.0 < ema(x, 3).iloc[-1] <= 5.0


def test_rsi_extremes() -> None:
    up = pd.Series(np.arange(1, 60, dtype=float))
    down = up[::-1].reset_index(drop=True)
    assert rsi(up).iloc[-1] > 95
    assert rsi(down).iloc[-1] < 5


def test_true_range_uses_previous_close(candles: pd.DataFrame) -> None:
    tr = true_range(candles)
    i = 10
    hi, lo, pc = candles["high"].iloc[i], candles["low"].iloc[i], candles["close"].iloc[i - 1]
    assert np.isclose(tr.iloc[i], max(hi - lo, abs(hi - pc), abs(lo - pc)))
    assert (atr(candles).dropna() > 0).all()


def test_macd_and_adx_shapes(candles: pd.DataFrame) -> None:
    m = macd(candles["close"])
    assert list(m.columns) == ["macd", "signal", "hist"]
    a = adx(candles).dropna()
    assert ((a >= 0) & (a <= 100)).all()


def test_donchian_excludes_the_current_candle(candles: pd.DataFrame) -> None:
    d = donchian(candles, 20)
    i = 100
    assert np.isclose(d["upper"].iloc[i], candles["high"].iloc[i - 20:i].max())


def test_swing_levels_and_nearest(candles: pd.DataFrame) -> None:
    lv = swing_levels(candles)
    price = float(candles["close"].iloc[-1])
    above = nearest(lv.get("resistance", []) + lv.get("support", []), price, above=True)
    assert above is None or above > price
