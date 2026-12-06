"""Debate: lays out the case for and against the strategy's direction, and nets them into one number.

Deterministic: weights are fixed here, not learned. The strategy proposes, the others can only support or oppose.
"""

from __future__ import annotations

from app.domain.schemas import AgentOpinion

NAME = "debate"
WEIGHTS = {"strategy": 0.4, "technical": 0.35, "market_context": 0.25}


def analyze(opinions: list[AgentOpinion]) -> AgentOpinion:
    by = {o.agent: o for o in opinions}
    strat = by.get("strategy")
    if strat is None or strat.stance == "NEUTRAL":
        return AgentOpinion(agent=NAME, stance="NEUTRAL", score=0.0, reasons=["nothing proposed, nothing to debate"])
    direction = 1.0 if strat.stance == "BUY" else -1.0
    bull: list[str] = []
    bear: list[str] = []
    net = 0.0
    for name, w in WEIGHTS.items():
        o = by.get(name)
        if o is None:
            continue
        net += w * o.score
        (bull if o.score * direction > 0 else bear if o.score * direction < 0 else []).append(
            f"{name}: {o.reasons[0] if o.reasons else o.stance}")
    vetoes = [f"{o.agent} veto: {o.reasons[0] if o.reasons else ''}" for o in opinions if o.veto]
    bear += vetoes
    reasons = [f"for {strat.stance}: " + ("; ".join(bull) or "nothing"),
               f"against {strat.stance}: " + ("; ".join(bear) or "nothing")]
    stance = "BUY" if net > 0.2 else "SELL" if net < -0.2 else "NEUTRAL"
    return AgentOpinion(agent=NAME, stance=stance, score=round(max(-1.0, min(1.0, net)), 3), reasons=reasons,
                        veto=bool(vetoes), facts={"for": len(bull), "against": len(bear)})
