"""Cost scenarios for the experiment: optimistic, central and stressed, identical for every strategy.

A scenario scales the base spread and slippage (config/experiment.yaml `costs`) and may add an entry delay (the
signal is acted on k candles later than planned). Spread widening raises the spread at the daily rollover, in the
thin Asian session and inside news windows. Prices are mid candles, so every executable price is an ASSUMPTION
(mid +/- half the modelled spread); reports say so. When real bid/ask candles exist they replace the model.

Fast timeframes (M5, M10, and any five-minute entry) get the stricter `fast` values of a scenario when it has them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.backtesting.engine import Costs
from app.domain.enums import Decision
from app.risk.news_blackout import NewsBlackout

ASSUMPTION = ("Prices are mid candles; entries and exits pay half a modelled spread plus slippage. This is an "
              "assumption about executable bid/ask prices, not a measurement.")


def scenario(cfg: dict[str, Any], name: str, fast: bool) -> dict[str, Any]:
    sc = dict(cfg["cost_scenarios"][name])
    if fast and isinstance(sc.get("fast"), dict):
        sc.update(sc["fast"])
    sc.pop("fast", None)
    return sc


def costs_for(base: Costs, sc: dict[str, Any]) -> Costs:
    return Costs(base.spread_usd * float(sc.get("spread_mult", 1.0)),
                 base.slippage_usd * float(sc.get("slippage_mult", 1.0)),
                 base.commission_usd * float(sc.get("commission_mult", 1.0)),
                 base.financing_usd_per_day * float(sc.get("financing_mult", 1.0)))


def spread_by_bar(index: pd.DatetimeIndex, base_spread: float, widening: dict[str, Any] | None,
                  blackout: NewsBlackout | None = None) -> np.ndarray:
    """Round-trip spread per candle (dollars per ounce). Multipliers do not stack: the largest one applies."""
    mult = np.ones(len(index))
    if widening:
        hours = pd.DatetimeIndex(index).tz_convert("UTC").hour.to_numpy()
        for rule in (widening.get("hours") or []):
            hit = np.isin(hours, list(rule["utc_hours"]))
            mult = np.where(hit, np.maximum(mult, float(rule["mult"])), mult)
        news_mult = float(widening.get("news_mult") or 1.0)
        if blackout is not None and news_mult > 1.0:
            near = np.array([blackout.active(t.to_pydatetime()) is not None for t in index])
            mult = np.where(near, np.maximum(mult, news_mult), mult)
    return base_spread * mult


def delay(dec: pd.DataFrame, bars: int) -> pd.DataFrame:
    """The same signals acted on `bars` candles later (entry-delay sensitivity). Stops and targets are unchanged; the
    backtester refuses a delayed entry that is already past its stop or target."""
    if bars <= 0:
        return dec
    out = dec.shift(bars)
    out["decision"] = out["decision"].fillna(Decision.NO_TRADE.value)
    return out
