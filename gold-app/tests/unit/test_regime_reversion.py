"""Idea 8 (2026-12-13): regime_reversion_v1 and the combined book."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.backtesting import experiment as ex
from app.backtesting import portfolio
from app.domain.enums import Decision, Granularity
from app.settings import ROOT
from app.strategy import catalog, ideas_v3
from app.strategy.ideas_v3 import ReversionParams, efficiency_ratio, regime_reversion

BUY, SELL = Decision.BUY.value, Decision.SELL.value


def _candles(close: np.ndarray, start: str = "2026-01-05 00:00") -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(close), freq="30min", tz="UTC")
    op = np.r_[close[0], close[:-1]]
    rng = np.random.default_rng(1)
    wig = np.abs(rng.normal(0, 0.4, len(close)))
    return pd.DataFrame({"open": op, "high": np.maximum(op, close) + wig, "low": np.minimum(op, close) - wig,
                         "close": close, "volume": 0.0}, index=idx)


def _ranging(n: int = 3000, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):                        # mean-reverting (Ornstein-Uhlenbeck) around 2000
        x[i] = x[i - 1] * 0.97 + rng.normal(0, 1.5)
    return _candles(2000 + x)


def test_efficiency_ratio_separates_trend_from_chop() -> None:
    trend = pd.Series(np.arange(100, dtype=float))
    chop = pd.Series(np.tile([0.0, 1.0], 50))
    assert efficiency_ratio(trend, 48).iloc[-1] == 1.0
    assert efficiency_ratio(chop, 48).iloc[-1] < 0.05


def test_trades_in_ranges_not_in_trends_and_never_looks_ahead() -> None:
    p = ReversionParams()
    rng_df = _ranging()
    out = regime_reversion(rng_df, rng_df, Granularity.M30, Granularity.M30, p)
    sig = out[out["decision"].isin([BUY, SELL])]
    assert len(sig) > 5
    s = np.where(sig["decision"] == BUY, 1.0, -1.0)
    assert ((sig["entry"] - sig["stop"]) * s > 0).all() and ((sig["target"] - sig["entry"]) * s > 0).all()
    assert (pd.DatetimeIndex(sig.index).hour < p.no_entry_from_utc).all()
    for cut in (1500, 2500):
        part = regime_reversion(rng_df.iloc[:cut], rng_df.iloc[:cut], Granularity.M30, Granularity.M30, p)
        assert (out["decision"].iloc[:cut].to_numpy() == part["decision"].to_numpy()).all()
    trend = _candles(2000 + np.cumsum(np.full(3000, 0.8)) + np.random.default_rng(2).normal(0, 1.5, 3000))
    t_out = regime_reversion(trend, trend, Granularity.M30, Granularity.M30, p)
    assert not t_out["decision"].isin([BUY, SELL]).any()               # a clean trend is never faded


def test_versioned_kept_out_of_the_league_and_its_own_experiment() -> None:
    spec = {s.id: s for s in catalog.all_strategies()}["regime_reversion_v1"]
    assert spec.version == "1.0.0" and spec.info.get("league") is False
    cfg = ex.load_config(ROOT / "config" / "experiment_v3.yaml")
    assert cfg["strategies"] == ["regime_reversion_v1"] and cfg["timeframes"] == ["M30", "H1"]   # v2 is forward-only
    assert "regime_reversion_v1" in ideas_v3.IDEAS
    base = ex.load_config(ROOT / "config" / "experiment_v2.yaml")
    for k in ("costs", "cost_scenarios", "evidence_gate", "splits", "holdout", "ranking"):
        assert cfg[k] == base[k], k


def test_book_combines_rules_with_equal_risk() -> None:
    def trades(rs: list[float], start: str) -> pd.DataFrame:
        t = pd.date_range(start, periods=len(rs), freq="15D", tz="UTC")
        return pd.DataFrame({"r": rs, "exit_time": t, "entry_time": t})
    a = trades([2.0, -1, -1, -1, 3.0, -1, -1, 2.5, -1, -1, -1, 2.0], "2025-01-01")
    b = trades([0.5, 0.4, -1, 0.6, 0.5, -1, 0.4, 0.5, 0.6, -1, 0.5, 0.4], "2025-01-08")
    out = portfolio.combine({"momentum": a, "reversion": b})
    assert out["rules"]["momentum"]["trades"] == 12 and out["book"]["trades"] == 24
    assert out["book"]["total_r"] == round(float(a["r"].sum() + b["r"].sum()), 2)
    assert out["rules"]["momentum"]["longest_losing_streak"] == 3
    assert out["monthly_correlation"] is not None and -1 <= out["monthly_correlation"] <= 1
