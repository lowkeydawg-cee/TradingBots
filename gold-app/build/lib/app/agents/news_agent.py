"""News: vetoes inside a blackout window and warns when a scheduled event is close."""

from __future__ import annotations

from datetime import datetime, timedelta

from app.domain.schemas import AgentOpinion
from app.risk.news_blackout import NewsBlackout

NAME = "news"


def analyze(blackout: NewsBlackout, now: datetime, warn_hours: float = 4.0) -> AgentOpinion:
    window = blackout.active(now)
    if window is not None:
        return AgentOpinion(agent=NAME, stance="NEUTRAL", score=0.0, veto=True,
                            reasons=[f"inside the {window.name} blackout until {window.end:%a %H:%M} UTC"],
                            facts={"blackout": window.name})
    soon = [w for w in blackout.upcoming(now, warn_hours) if w.start > now]
    reasons = [f"{w.name} at {w.start + (w.end - w.start) / 2:%a %H:%M} UTC" for w in soon[:3]] or \
        ["no scheduled event in the next hours"]
    near = soon and soon[0].start - now < timedelta(hours=1)
    return AgentOpinion(agent=NAME, stance="NEUTRAL", score=0.0, veto=bool(near),
                        reasons=(["event within the hour: standing aside"] if near else []) + reasons,
                        facts={"next_event": soon[0].name if soon else None})
