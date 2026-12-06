"""Volatility measures. Backward-looking only."""

from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Wilder's Average True Range, in dollars per ounce."""
    return true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def realized_vol(close: pd.Series, n: int = 20) -> pd.Series:
    """Standard deviation of log returns over n bars (per bar, not annualized)."""
    return np.log(close).diff().rolling(n, min_periods=n).std()


def percentile_rank(x: pd.Series, n: int = 250) -> pd.Series:
    """Where today's value sits among the last n values, 0-1."""
    return x.rolling(n, min_periods=max(20, n // 5)).apply(lambda w: float((w[:-1] < w[-1]).mean()), raw=True)
