"""Strategy: what the gold breakout rules say on the newest closed candle."""

from __future__ import annotations

import pandas as pd

from app.domain.enums import Decision
from app.domain.schemas import AgentOpinion
from app.strategy.gold_breakout import BreakoutParams, explain, signals

NAME = "strategy"


def analyze(df: pd.DataFrame, p: BreakoutParams) -> AgentOpinion:
    sig = signals(df, p)
    row = sig.iloc[-1].copy()
    row["close"] = df["close"].iloc[-1]
    d = row["decision"]
    facts: dict[str, float | str | None] = {k: (None if pd.isna(row[k]) else round(float(row[k]), 3))
                                            for k in ("entry", "stop", "target", "atr", "upper", "lower")}
    facts["regime"] = str(row["regime"])
    stance = "BUY" if d == Decision.BUY.value else "SELL" if d == Decision.SELL.value else "NEUTRAL"
    score = 1.0 if stance == "BUY" else -1.0 if stance == "SELL" else 0.0
    return AgentOpinion(agent=NAME, stance=stance, score=score, reasons=explain(row, p), facts=facts)
