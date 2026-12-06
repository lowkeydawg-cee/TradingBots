"""Checks that no decision could have seen the future.

1. Truncation test: decisions computed on the full history must equal decisions computed on history cut at
   any earlier candle, for every candle up to the cut. Any difference means a feature peeked ahead.
2. Fill test: every trade is entered strictly after the candle whose close produced its signal.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from app.domain.errors import GoldAppError


class LeakageError(GoldAppError):
    pass


def assert_no_lookahead(decide: Callable[[pd.DataFrame], pd.DataFrame], df: pd.DataFrame,
                        cuts: Iterable[int], columns: tuple[str, ...] = ("decision", "stop", "target")) -> None:
    full = decide(df)
    for cut in cuts:
        part = decide(df.iloc[:cut])
        for col in columns:
            a, b = full[col].iloc[:cut], part[col]
            if not (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)):
                same = (a.astype(str).to_numpy() == b.astype(str).to_numpy())
            else:
                same = np.isclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True, rtol=1e-9)
            if not same.all():
                first = a.index[int(np.argmin(same))]
                raise LeakageError(f"'{col}' at {first} changes when later candles are added (look-ahead)")


def assert_fills_after_signals(trades: pd.DataFrame) -> None:
    if trades.empty:
        return
    bad = trades[trades["entry_time"] <= trades["signal_time"]]
    if not bad.empty:
        raise LeakageError(f"{len(bad)} trades filled on or before their signal candle")
