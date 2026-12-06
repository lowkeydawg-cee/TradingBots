"""Reviewer: turns the agents' opinions into one TradeProposal, or NO_TRADE.

A trade needs all of: the strategy proposes it, no agent vetoes, the technical view does not oppose it, and the
agreement score reaches the minimum. An optional AI reviewer may then CONFIRM or VETO, never create or change a
trade: its answer must be strict JSON that matches the deterministic proposal exactly (see parse_ai_proposal).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import datetime

from app.domain.enums import Decision, Granularity, Regime
from app.domain.errors import OrderRejectedError
from app.domain.schemas import AgentOpinion, TradeProposal, parse_ai_proposal

NAME = "reviewer"
AIReviewer = Callable[[str], str]


def proposal_id(granularity: Granularity, data_time: datetime, strategy: str) -> str:
    h = hashlib.sha256(f"{granularity.value}|{data_time.isoformat()}|{strategy}".encode()).hexdigest()[:10]
    return f"{granularity.value}-{data_time:%Y%m%d%H%M}-{h}"


def review(opinions: list[AgentOpinion], granularity: Granularity, data_time: datetime, strategy: str,
           min_score: float, ai: AIReviewer | None = None) -> TradeProposal:
    by = {o.agent: o for o in opinions}
    strat, tech, debate = by.get("strategy"), by.get("technical"), by.get("debate")
    regime = Regime(str((by.get("market_context") or strat or AgentOpinion(agent="x", stance="NEUTRAL", score=0))
                        .facts.get("regime", Regime.UNKNOWN.value)))
    base = {"proposal_id": proposal_id(granularity, data_time, strategy), "granularity": granularity,
            "strategy": strategy, "regime": regime, "data_time": data_time}

    def no_trade(*why: str) -> TradeProposal:
        reasons = list(why) + [r for o in opinions for r in o.reasons[:2]]
        return TradeProposal(decision=Decision.NO_TRADE, rationale=reasons[:40], **base)

    if strat is None or strat.stance == "NEUTRAL":
        return no_trade("NO_TRADE: the strategy has no setup on this candle")
    direction = 1.0 if strat.stance == "BUY" else -1.0
    vetoes = [o.agent for o in opinions if o.veto]
    if vetoes:
        return no_trade(f"NO_TRADE: vetoed by {', '.join(sorted(set(vetoes)))}")
    if tech is not None and tech.score * direction < -0.2:
        return no_trade(f"NO_TRADE: the technical view opposes a {strat.stance} ({tech.score:+.2f})")
    agreement = max(0.0, min(1.0, (debate.score if debate else strat.score) * direction))
    if agreement < min_score:
        return no_trade(f"NO_TRADE: agreement {agreement:.2f} below the minimum {min_score:.2f}")
    f = strat.facts
    proposal = TradeProposal(decision=Decision(strat.stance), entry=float(f["entry"]),  # type: ignore[arg-type]
                             stop_loss=float(f["stop"]), take_profit=float(f["target"]),  # type: ignore[arg-type]
                             score=round(agreement, 3), rationale=[r for o in opinions for r in o.reasons][:40], **base)
    return proposal if ai is None else ai_check(proposal, ai)


def ai_check(proposal: TradeProposal, ai: AIReviewer) -> TradeProposal:
    """Asks an AI to confirm. Anything but an exact, valid confirmation turns the trade into NO_TRADE."""
    prompt = ("You review a gold (XAU_USD) demo trade proposal. Reply with ONLY one JSON object: either this exact "
              "proposal unchanged to confirm it, or the same object with \"decision\": \"NO_TRADE\" and entry, "
              "stop_loss, take_profit set to null to veto it. Proposal:\n" + proposal.model_dump_json())
    keep = {"proposal_id", "granularity", "strategy", "regime", "data_time"}
    veto_base = proposal.model_dump(include=keep)
    try:
        answer = parse_ai_proposal(ai(prompt))
    except OrderRejectedError as exc:
        return TradeProposal(decision=Decision.NO_TRADE, rationale=[f"NO_TRADE: AI review unusable: {exc}"],
                             **veto_base)
    except Exception as exc:  # the AI service failing must never let a trade through
        return TradeProposal(decision=Decision.NO_TRADE,
                             rationale=[f"NO_TRADE: AI review failed: {type(exc).__name__}"],
                             **veto_base)
    if answer.decision is Decision.NO_TRADE:
        return TradeProposal(decision=Decision.NO_TRADE, rationale=["NO_TRADE: vetoed by the AI reviewer",
                                                                    *answer.rationale][:40], **veto_base)
    same = all(json.dumps(getattr(answer, k), default=str) == json.dumps(getattr(proposal, k), default=str)
               for k in ("proposal_id", "decision", "entry", "stop_loss", "take_profit", "data_time"))
    if not same:
        return TradeProposal(decision=Decision.NO_TRADE, rationale=["NO_TRADE: the AI changed the trade instead of "
                                                                    "confirming or vetoing it"], **veto_base)
    return proposal
