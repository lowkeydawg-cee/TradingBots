"""Market context: regime, trading session, volatility, spread and data quality. Can veto."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from app.domain.enums import Regime
from app.domain.schemas import AgentOpinion, Quote
from app.indicators.volatility import atr, percentile_rank
from app.market_data.data_quality import QualityReport
from app.strategy.regime import current

NAME = "market_context"


def session(t: datetime) -> str:
    h = t.hour
    if 0 <= h < 7:
        return "Asia"
    if 7 <= h < 13:
        return "London"
    if 13 <= h < 21:
        return "New York"
    return "late New York"


def analyze(df: pd.DataFrame, quote: Quote | None, quality: QualityReport, max_spread: float,
            now: datetime) -> AgentOpinion:
    reasons: list[str] = []
    veto = False
    if not quality.ok:
        veto = True
        reasons += [f"data: {p}" for p in quality.problems]
    reg = current(df) if len(df) else Regime.UNKNOWN
    reasons.append(f"regime {reg.value}, {session(now)} session")
    vol_rank = percentile_rank(atr(df) / df["close"], 250).iloc[-1] if len(df) > 60 else float("nan")
    if reg is Regime.VOLATILE:
        veto = True
        reasons.append("volatility in the top few percent of its history: standing aside")
    elif reg is Regime.UNKNOWN:
        veto = True
        reasons.append("not enough history to judge the regime")
    if quote is not None and quote.spread > max_spread:
        veto = True
        reasons.append(f"spread ${quote.spread:.2f} too wide")
    score = {Regime.TREND_UP: 0.5, Regime.TREND_DOWN: -0.5}.get(reg, 0.0)
    stance = "BUY" if score > 0 else "SELL" if score < 0 else "NEUTRAL"
    return AgentOpinion(agent=NAME, stance=stance, score=score, reasons=reasons, veto=veto,
                        facts={"regime": reg.value, "session": session(now),
                               "volatility_rank": None if pd.isna(vol_rank) else round(float(vol_rank), 3),
                               "spread": None if quote is None else round(quote.spread, 3)})
