"""Every strategy behind one interface, so they can be compared on exactly the same data, costs, risk limits and
news rules (app/backtesting/compare.py). Each one turns candles into per-bar decisions; none of them places an
order. Rules are fixed in code and versioned: a change means a new version, judged on a fresh validation period.

The id, version, description, creation date and known weaknesses of each live in config/strategies.yaml.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from app.domain.enums import Decision, Granularity, Regime
from app.indicators.technical import ema, rsi, sma
from app.indicators.volatility import atr
from app.risk.news_blackout import NewsBlackout
from app.settings import ROOT
from app.strategy import gold_breakout
from app.strategy.regime import regimes
from app.strategy.smc import strategy as smc_strategy

COLUMNS = ["decision", "entry", "stop", "target", "atr"]
REGISTRY_FILE = ROOT / "config" / "strategies.yaml"

# decide(df, htf, g, htf_g, params, blackout) -> DataFrame[COLUMNS]
Decide = Callable[[pd.DataFrame, pd.DataFrame, Granularity, Granularity, Any, NewsBlackout | None], pd.DataFrame]


def _frame(df: pd.DataFrame, buy: pd.Series, sell: pd.Series, stop_dist: pd.Series, target_dist: pd.Series,
           a: pd.Series) -> pd.DataFrame:
    close = df["close"]
    sign = np.where(buy, 1.0, np.where(sell, -1.0, np.nan))
    dec = np.where(buy, Decision.BUY.value, np.where(sell, Decision.SELL.value, Decision.NO_TRADE.value))
    return pd.DataFrame({"decision": dec, "entry": close.where(buy | sell), "stop": close - sign * stop_dist,
                         "target": close + sign * target_dist, "atr": a}, index=df.index)


# --- 1. volatility-filtered breakout (the app's live strategy) ---------------------------------------------------
def breakout(df: pd.DataFrame, htf: pd.DataFrame, g: Granularity, htf_g: Granularity, p: Any,
             blackout: NewsBlackout | None = None) -> pd.DataFrame:
    return gold_breakout.signals(df, p)[COLUMNS]


# --- 2. simple EMA trend following -------------------------------------------------------------------------------
class EMAParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    fast: int = Field(default=20, ge=2)
    slow: int = Field(default=50, ge=5)
    trend: int = Field(default=200, ge=20)
    stop_atr: float = Field(default=2.0, gt=0)
    reward_risk: float = Field(default=2.0, gt=0)
    max_hold_bars: int = 60

    @property
    def warmup(self) -> int:
        return self.trend + 20


def ema_trend(df: pd.DataFrame, htf: pd.DataFrame, g: Granularity, htf_g: Granularity, p: EMAParams,
              blackout: NewsBlackout | None = None) -> pd.DataFrame:
    """BUY when the fast EMA crosses above the slow EMA while the close is above the trend EMA; SELL mirrored.
    Stop stop_atr x ATR away, target reward_risk x that distance."""
    c = df["close"]
    f, s, tr, a = ema(c, p.fast), ema(c, p.slow), ema(c, p.trend), atr(df)
    up = (f > s) & (f.shift(1) <= s.shift(1)) & (c > tr) & a.notna()
    dn = (f < s) & (f.shift(1) >= s.shift(1)) & (c < tr) & a.notna()
    return _frame(df, up, dn, p.stop_atr * a, p.stop_atr * a * p.reward_risk, a)


# --- 3. mean reversion -------------------------------------------------------------------------------------------
class MeanRevParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    n: int = Field(default=20, ge=5)
    bands: float = Field(default=2.0, gt=0)
    rsi_n: int = Field(default=14, ge=2)
    rsi_low: float = Field(default=30.0, ge=1, le=50)
    stop_atr: float = Field(default=1.5, gt=0)
    max_hold_bars: int = 20

    @property
    def warmup(self) -> int:
        return 260


def mean_reversion(df: pd.DataFrame, htf: pd.DataFrame, g: Granularity, htf_g: Granularity, p: MeanRevParams,
                   blackout: NewsBlackout | None = None) -> pd.DataFrame:
    """Only in a RANGE regime: BUY a close below the lower band (n-bar mean - bands x std) with RSI below rsi_low,
    aiming back at the mean; SELL mirrored. Stop stop_atr x ATR beyond the close."""
    c = df["close"]
    m, sd, r, a = sma(c, p.n), c.rolling(p.n).std(), rsi(c, p.rsi_n), atr(df)
    rng = regimes(df) == Regime.RANGE.value
    buy = rng & (c < m - p.bands * sd) & (r < p.rsi_low) & a.notna()
    sell = rng & (c > m + p.bands * sd) & (r > 100 - p.rsi_low) & a.notna()
    out = _frame(df, buy, sell, p.stop_atr * a, (m - c).abs(), a)
    return out


# --- 4. SMC structure and liquidity --------------------------------------------------------------------------------
def smc(df: pd.DataFrame, htf: pd.DataFrame, g: Granularity, htf_g: Granularity, p: smc_strategy.SMCParams,
        blackout: NewsBlackout | None = None) -> pd.DataFrame:
    dec, _ = smc_strategy.analyze(df, htf, g, htf_g, p, blackout, detail_for="none")
    return dec[COLUMNS]


@dataclass
class StrategySpec:
    id: str
    version: str
    decide: Decide
    params: Any
    candidates: list[Any] = field(default_factory=list)      # the ONLY settings validation may choose between
    info: dict[str, Any] = field(default_factory=dict)        # description, created, known weaknesses (yaml)


def registry_info(path: Path = REGISTRY_FILE) -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(path.read_text()) or {}
    return {s["id"]: s for s in data.get("strategies", [])}


def all_strategies() -> list[StrategySpec]:
    info = registry_info()
    BP, SP = gold_breakout.BreakoutParams, smc_strategy.SMCParams
    specs = [
        StrategySpec("smc_liquidity", smc_strategy.VERSION, smc, SP(),
                     [SP(), SP(require_discount=False), SP(min_rr=1.5), SP(sessions=("asia", "london", "new_york"))]),
        StrategySpec("ema_trend", "1.0.0", ema_trend, EMAParams(),
                     [EMAParams(), EMAParams(fast=10, slow=30), EMAParams(stop_atr=3.0)]),
        StrategySpec("vol_breakout", "1.0.0", breakout, BP(),
                     [BP(), BP(channel=40), BP(stop_atr=2.5)]),
        StrategySpec("mean_reversion", "1.0.0", mean_reversion, MeanRevParams(),
                     [MeanRevParams(), MeanRevParams(bands=2.5), MeanRevParams(stop_atr=2.0)]),
    ]
    for s in specs:
        s.info = info.get(s.id, {})
        if s.info.get("version") not in (None, s.version):
            raise ValueError(f"{s.id}: code version {s.version} but config/strategies.yaml says "
                             f"{s.info.get('version')}: record every change as a new version")
    return specs
