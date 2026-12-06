"""Signal engine: candles in, one validated TradeProposal (or NO_TRADE) plus every agent's opinion out."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from app.agents import debate_agent, market_context_agent, news_agent, reviewer_agent, strategy_agent, technical_agent
from app.agents.reviewer_agent import AIReviewer
from app.domain.enums import Decision, Granularity
from app.domain.schemas import AgentOpinion, Quote, TradeProposal
from app.market_data.data_quality import check
from app.risk.limits import RiskLimits
from app.risk.news_blackout import NewsBlackout
from app.strategy.gold_breakout import NAME, BreakoutParams


class SignalEngine:
    def __init__(self, limits: RiskLimits, blackout: NewsBlackout, params: BreakoutParams = BreakoutParams(),
                 ai: AIReviewer | None = None) -> None:
        self.limits, self.blackout, self.params, self.ai = limits, blackout, params, ai

    def analyze(self, df: pd.DataFrame, granularity: Granularity, quote: Quote | None = None,
                now: datetime | None = None) -> tuple[TradeProposal, list[AgentOpinion]]:
        """Decides on the newest CLOSED candle in df. Data problems give NO_TRADE, never an exception."""
        now = now or datetime.now(UTC)
        quality = check(df, granularity, now, min_candles=self.params.warmup,
                        max_age_bars=self.limits.max_candle_age_bars)
        data_time = quality.last_close or now
        if not quality.ok and (df is None or len(df) < 30):
            ctx = AgentOpinion(agent="market_context", stance="NEUTRAL", score=0.0, veto=True,
                               reasons=[f"data: {p}" for p in quality.problems])
            return reviewer_agent.review([ctx], granularity, data_time, NAME, self.limits.min_score), [ctx]
        opinions = [market_context_agent.analyze(df, quote, quality, self.limits.max_spread_usd, now),
                    technical_agent.analyze(df),
                    news_agent.analyze(self.blackout, now),
                    strategy_agent.analyze(df, self.params)]
        opinions.append(debate_agent.analyze(opinions))
        proposal = reviewer_agent.review(opinions, granularity, data_time, NAME, self.limits.min_score, self.ai)
        return proposal, opinions

    @staticmethod
    def is_trade(p: TradeProposal) -> bool:
        return p.decision is not Decision.NO_TRADE
