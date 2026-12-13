"""Idea 5 (2026-12-13): donchian_momentum_v2 = the momentum leader with a sell filter, judged forward only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.backtesting import forward
from app.domain.enums import Decision, Granularity
from app.strategy import catalog
from app.strategy.ideas_v2 import MomentumParams, donchian_momentum
from app.strategy.ideas_v3 import SellFilterParams, donchian_momentum_sell_filter, last_day_below_average

BUY, SELL = Decision.BUY.value, Decision.SELL.value
H1 = Granularity.H1


def _h1(n: int = 24 * 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # up for a while, then down, then up: both filter states occur
    drift = np.r_[np.full(n // 3, 0.08), np.full(n // 3, -0.1), np.full(n - 2 * (n // 3), 0.06)]
    close = 2000 + np.cumsum(drift + rng.normal(0, 2.0, n))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    op = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"open": op, "high": np.maximum(op, close) + 1, "low": np.minimum(op, close) - 1,
                         "close": close, "volume": 0.0}, index=idx)


def test_buys_unchanged_and_sells_only_in_a_falling_daily_trend() -> None:
    df = _h1()
    v1 = donchian_momentum(df, df, H1, H1, MomentumParams())
    v2 = donchian_momentum_sell_filter(df, df, H1, H1, SellFilterParams())
    pd.testing.assert_frame_equal(v1[v1["decision"] == BUY], v2[v2["decision"] == BUY])
    s1, s2 = v1.index[v1["decision"] == SELL], v2.index[v2["decision"] == SELL]
    assert set(s2) <= set(s1) and 0 < len(s2) < len(s1)                 # the filter is not vacuous either way
    down = last_day_below_average(df, 50)
    assert down.loc[s2].all() and not down.loc[s1.difference(s2)].any()


def test_filter_uses_only_finished_days() -> None:
    df = _h1()
    full = last_day_below_average(df, 50)
    cut = df.index[len(df) // 2]
    part = last_day_below_average(df[df.index <= cut], 50)
    pd.testing.assert_series_equal(full[full.index <= cut], part)       # future candles change nothing earlier
    day = cut.normalize()
    assert full[(full.index >= day) & (full.index < day + pd.Timedelta(days=1))].nunique() == 1   # fixed all day


def test_v2_is_a_new_version_and_followed_forward_only() -> None:
    spec = catalog.get("donchian_momentum_v2")
    assert spec.version == "1.0.0" and spec.info["league"] is False      # no reminders
    assert catalog.get("donchian_momentum_v1").params == MomentumParams()   # the leader is untouched
    cfg = forward.load_config(forward.CANDIDATES_CONFIG)
    assert cfg["strategies"] == ["donchian_momentum_v2"] and cfg["start"] == "2026-12-14"
    assert cfg["warmup_days"] >= 70 and "0.10R" in cfg["judgement"]
    leaders = forward.load_config(forward.LEADERS_CONFIG)
    assert "donchian_momentum_v2" not in leaders["strategies"]
