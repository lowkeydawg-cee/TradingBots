"""Support and resistance from past highs and lows. Backward-looking only."""

from __future__ import annotations

import pandas as pd


def donchian(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Highest high and lowest low of the n bars BEFORE each bar (the current bar is excluded, so a close above
    `upper` is a genuine breakout of the prior range)."""
    return pd.DataFrame({"upper": df["high"].shift(1).rolling(n, min_periods=n).max(),
                         "lower": df["low"].shift(1).rolling(n, min_periods=n).min()})


def swing_levels(df: pd.DataFrame, left: int = 3, right: int = 3, keep: int = 5) -> dict[str, list[float]]:
    """Recent confirmed swing highs (resistance) and lows (support). A swing needs `right` later bars to be
    confirmed, so the newest `right` bars can never create one: no peeking."""
    highs, lows = df["high"].to_numpy(), df["low"].to_numpy()
    res: list[float] = []
    sup: list[float] = []
    for i in range(left, len(df) - right):
        window_h = highs[i - left:i + right + 1]
        window_l = lows[i - left:i + right + 1]
        if highs[i] == window_h.max():
            res.append(float(highs[i]))
        if lows[i] == window_l.min():
            sup.append(float(lows[i]))
    return {"resistance": res[-keep:], "support": sup[-keep:]}


def nearest(levels: list[float], price: float, above: bool) -> float | None:
    side = [lv for lv in levels if (lv > price if above else lv < price)]
    if not side:
        return None
    return min(side) if above else max(side)
