"""Technical view: trend, momentum and trend strength, as one score from -1 (sell) to +1 (buy)."""

from __future__ import annotations

import math

import pandas as pd

from app.domain.schemas import AgentOpinion
from app.indicators.technical import adx, ema, macd, rsi

NAME = "technical"


def analyze(df: pd.DataFrame) -> AgentOpinion:
    close = df["close"]
    last = float(close.iloc[-1])
    e50, e200 = ema(close, 50).iloc[-1], ema(close, 200).iloc[-1]
    r, hist, strength = rsi(close).iloc[-1], macd(close)["hist"].iloc[-1], adx(df).iloc[-1]
    votes: list[tuple[float, str]] = []
    if pd.notna(e200):
        votes.append((1.0 if last > e200 else -1.0, f"price {'above' if last > e200 else 'below'} the 200 EMA"))
    if pd.notna(e50) and pd.notna(e200):
        votes.append((1.0 if e50 > e200 else -1.0, f"50 EMA {'above' if e50 > e200 else 'below'} the 200 EMA"))
    if pd.notna(hist):
        votes.append((0.5 if hist > 0 else -0.5, f"MACD momentum {'rising' if hist > 0 else 'falling'}"))
    if pd.notna(r):
        if r > 75:
            votes.append((-0.5, f"RSI {r:.0f}: stretched upward"))
        elif r < 25:
            votes.append((0.5, f"RSI {r:.0f}: stretched downward"))
        else:
            votes.append((0.25 if r > 50 else -0.25, f"RSI {r:.0f}"))
    if not votes:
        return AgentOpinion(agent=NAME, stance="NEUTRAL", score=0.0, reasons=["not enough history"])
    score = sum(v for v, _ in votes) / sum(abs(v) for v, _ in votes)
    if pd.notna(strength) and strength < 18:
        score *= 0.5
        votes.append((0.0, f"weak trend (ADX {strength:.0f}): score halved"))
    score = max(-1.0, min(1.0, score))
    stance = "BUY" if score > 0.2 else "SELL" if score < -0.2 else "NEUTRAL"

    def f(x: object) -> float | None:
        return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 2)  # type: ignore[arg-type]

    return AgentOpinion(agent=NAME, stance=stance, score=round(score, 3), reasons=[w for _, w in votes],
                        facts={"rsi": f(r), "adx": f(strength), "ema50": f(e50), "ema200": f(e200)})
