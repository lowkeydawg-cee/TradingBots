"""Context worker: news and economic events, public sentiment (both throttled), and trade-idea outcomes.

Context only: nothing here touches a decision, the risk engine or an order. A failing source is recorded and the
rest carries on.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.container import Container
from app.context import ideas, news, sentiment
from app.logging_config import get_logger
from app.settings import ROOT

log = get_logger("context_worker")
STAMPS = ROOT / "data" / "context"


def _due(name: str, minutes: float, folder: Path = STAMPS) -> bool:
    p = folder / f"{name}.stamp"
    try:
        last = float(p.read_text())
    except (OSError, ValueError):
        last = 0.0
    if time.time() - last < minutes * 60:
        return False
    folder.mkdir(parents=True, exist_ok=True)
    p.write_text(str(time.time()))
    return True


def run_once(c: Container, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    out: dict[str, Any] = {}
    if _due("news", float(news.load_config().get("refresh_minutes", 30))):
        res = news.refresh(c.sessions, now=now)
        out["news"] = {k: v for k, v in res.items() if k != "new_keys"}
        key = c.settings.anthropic_api_key.get_secret_value()
        if key and res["new_keys"]:
            from app.llm.client import build_client
            out["news"]["summarized"] = news.summarize(c.sessions, build_client(c.sessions, key), res["new_keys"])
    if c.settings.sentiment_sources and _due("sentiment", float(sentiment.load_config()["refresh_minutes"])):
        out["sentiment"] = sentiment.refresh(c.sessions, sentiment.build_sources(c.settings), now)
    out["ideas_changed"] = ideas.resolve(c.sessions, lambda g: c.candles.load(g, limit=20_000), now)
    return out
