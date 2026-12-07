"""Context views: multi-source price agreement, news and economic events, public sentiment and trade ideas.

Observational only. Nothing here can place, change or approve a trade; ideas and sentiment are records, never
triggers. POSTs only refresh context or record an idea.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import container
from app.container import Container
from app.context import agreement, ideas, news, sentiment, verification

router = APIRouter(prefix="/api", tags=["context"])


def _agreement_view(c: Container) -> dict[str, Any]:
    row = verification.latest(c.sessions)
    ok, why = verification.entries_allowed(c.sessions)
    base = {"execution_source": c.provider.name, "references_configured": [r for r in (
        c.settings.reference_sources or "").split(",") if r.strip()],
        "thresholds": {k: agreement.load_config()[k] for k in ("green_bp", "red_bp", "max_age_seconds")},
        "new_paper_entries_allowed_by_agreement": ok, "why": why,
        "rule": "Only the execution source is used for decisions and simulated fills. Prices are never averaged."}
    if row is None:
        return {**base, "level": None, "note": "Not checked yet: the worker checks every pass."}
    return {**base, "level": row.level, "checked_at": row.checked_at.isoformat(), "reasons": row.reasons,
            "max_divergence_bp": row.max_divergence_bp, "sources": (row.detail or {}).get("sources", {}),
            "incident": row.incident}


@router.get("/sources")
def sources(n: int = Query(30, ge=1, le=300), c: Container = Depends(container)) -> dict[str, Any]:
    return {**_agreement_view(c), "snapshots": verification.recent_snapshots(c.sessions, n)}


@router.post("/sources/check")
def sources_check(c: Container = Depends(container)) -> dict[str, Any]:
    verification.check(c)
    return _agreement_view(c)


@router.get("/news")
def news_list(kind: str | None = Query(None, pattern="^(news|event)$"), n: int = Query(50, ge=1, le=300),
              c: Container = Depends(container)) -> dict[str, Any]:
    return {"items": news.latest(c.sessions, kind, n),
            "note": "Verified = published by the institution itself, or the same headline from two established "
                    "publishers. AI summaries are labelled and may be wrong. News never places a trade."}


@router.post("/news/refresh")
def news_refresh(c: Container = Depends(container)) -> dict[str, Any]:
    res = news.refresh(c.sessions)
    return {k: v for k, v in res.items() if k != "new_keys"}


@router.get("/sentiment")
def sentiment_view(c: Container = Depends(container)) -> dict[str, Any]:
    snap = sentiment.snapshot(c.sessions)
    snap["configured"] = [x.strip() for x in (c.settings.sentiment_sources or "").split(",") if x.strip()]
    return snap


@router.post("/sentiment/refresh")
def sentiment_refresh(c: Container = Depends(container)) -> dict[str, Any]:
    if not c.settings.sentiment_sources:
        raise HTTPException(400, "no sentiment source configured (SENTIMENT_SOURCES in .env)")
    status = sentiment.refresh(c.sessions, sentiment.build_sources(c.settings))
    return sentiment.snapshot(c.sessions, status=status)


@router.get("/ideas")
def ideas_list(n: int = Query(50, ge=1, le=500), c: Container = Depends(container)) -> dict[str, Any]:
    return {"ideas": ideas.latest(c.sessions, n), "performance": ideas.performance(c.sessions)}


@router.post("/ideas")
def ideas_add(idea: ideas.IdeaIn, c: Container = Depends(container)) -> dict[str, Any]:
    try:
        idea_id = ideas.add(c.sessions, idea, datetime.now(UTC))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"id": idea_id, "note": "Recorded. An idea is scored against later prices; it never places a trade."}
