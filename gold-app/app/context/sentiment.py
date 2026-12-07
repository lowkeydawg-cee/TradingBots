"""Public sentiment from permitted APIs (Stocktwits, Reddit), as OBSERVATIONAL context only.

Never verified information and never a trade trigger: nothing in the strategy, risk or execution code imports this
module. Every snapshot carries its sample size and timestamp, and a small sample is flagged.

Per post: source, post id, an author pseudonym (a short hash, never the handle), a short excerpt (not the full text),
created time, engagement, symbol/topic, sentiment label and score, and duplicate/spam status.
"""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.context.sources import error_kind
from app.domain.models import SentimentPostRow
from app.logging_config import get_logger
from app.settings import ROOT
from app.storage.database import session_scope

CONFIG = ROOT / "config" / "sentiment.yaml"
STATUS_FILE = ROOT / "data" / "context" / "sentiment_status.json"
log = get_logger("sentiment")
BULL = ("buy", "long", "bull", "bullish", "rally", "breakout", "higher", "calls", "moon", "support", "accumulate")
BEAR = ("sell", "short", "bear", "bearish", "dump", "crash", "lower", "puts", "resistance", "drop", "fade")


@lru_cache(maxsize=2)
def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text()))


class SentimentError(Exception):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


@dataclass
class Post:
    source: str
    post_id: str
    author: str
    text: str
    created_at: datetime | None
    engagement: int
    topic: str
    tag: str = ""                    # the poster's own bullish/bearish tag, where the source has one


def pseudonym(source: str, author: str) -> str:
    return hashlib.sha256(f"{source}:{author}".encode()).hexdigest()[:10] if author else ""


def score_text(text: str, tag: str = "") -> float:
    """-1..1. The poster's own tag wins; otherwise a small fixed word list (deterministic, documented)."""
    if tag.lower() == "bullish":
        return 1.0
    if tag.lower() == "bearish":
        return -1.0
    words = re.findall(r"[a-z]+", text.lower())
    b, s = sum(w in BULL for w in words), sum(w in BEAR for w in words)
    return round((b - s) / (b + s), 3) if b + s else 0.0


def label_of(score: float, th: float) -> str:
    return "bullish" if score > th else "bearish" if score < -th else "neutral"


def text_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.lower()).strip().encode()).hexdigest()[:16]


class SentimentSource(ABC):
    name = "base"

    @abstractmethod
    def fetch(self) -> list[Post]:
        """Raises SentimentError on refusals, rate limits or failures."""

    def _get(self, client: httpx.Client, url: str, **kw: Any) -> Any:
        try:
            r = client.get(url, **kw)
        except httpx.HTTPError as exc:
            raise SentimentError("error", type(exc).__name__) from None
        if r.status_code >= 400:
            raise SentimentError(error_kind(r.status_code, r.text[:200]), f"HTTP {r.status_code}")
        return r.json()


class StocktwitsSource(SentimentSource):
    name = "stocktwits"
    URL = "https://api.stocktwits.com/api/2/streams/symbol/{symbol}.json"

    def __init__(self, symbols: list[str], client: httpx.Client | None = None) -> None:
        self.symbols = symbols
        self.client = client or httpx.Client(timeout=15, headers={"User-Agent": "gold-app/1.0"})

    def fetch(self) -> list[Post]:
        out = []
        for sym in self.symbols:
            d = self._get(self.client, self.URL.format(symbol=sym))
            for m in d.get("messages") or []:
                sent = ((m.get("entities") or {}).get("sentiment") or {}) or {}
                created = m.get("created_at")
                out.append(Post("stocktwits", str(m["id"]), str((m.get("user") or {}).get("username", "")),
                                str(m.get("body", "")),
                                datetime.fromisoformat(created.replace("Z", "+00:00")) if created else None,
                                int((m.get("likes") or {}).get("total", 0) or 0), sym, str(sent.get("basic") or "")))
        return out


class RedditSource(SentimentSource):
    """Reddit's official OAuth API with an application-only token (a free "script" app)."""

    name = "reddit"
    TOKEN = "https://www.reddit.com/api/v1/access_token"  # noqa: S105 (a URL, not a password)
    URL = "https://oauth.reddit.com/r/{sub}/new"

    def __init__(self, client_id: str, secret: str, subs: list[str], must: list[str], user_agent: str,
                 client: httpx.Client | None = None) -> None:
        if not (client_id and secret):
            raise SentimentError("not_configured", "REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET not set")
        self.auth, self.subs, self.must = (client_id, secret), subs, [m.lower() for m in must]
        self.client = client or httpx.Client(timeout=15, headers={"User-Agent": user_agent})

    def fetch(self) -> list[Post]:
        try:
            r = self.client.post(self.TOKEN, auth=self.auth, data={"grant_type": "client_credentials"})
        except httpx.HTTPError as exc:
            raise SentimentError("error", type(exc).__name__) from None
        if r.status_code >= 400:
            raise SentimentError(error_kind(r.status_code, r.text[:200]), f"token HTTP {r.status_code}")
        token = r.json().get("access_token")
        if not token:
            raise SentimentError("terms_restricted", "no access token")
        out = []
        for sub in self.subs:
            d = self._get(self.client, self.URL.format(sub=sub), params={"limit": 50},
                          headers={"Authorization": f"bearer {token}"})
            for ch in (d.get("data") or {}).get("children") or []:
                p = ch.get("data") or {}
                text = f"{p.get('title', '')} {p.get('selftext', '')}"
                if not any(w in text.lower() for w in self.must):
                    continue
                created = p.get("created_utc")
                out.append(Post("reddit", str(p.get("id")), str(p.get("author", "")), text,
                                datetime.fromtimestamp(float(created), UTC) if created else None,
                                int(p.get("score", 0) or 0) + int(p.get("num_comments", 0) or 0), f"r/{sub}"))
        return out


def build_sources(settings: Any, cfg: dict[str, Any] | None = None) -> list[SentimentSource | SentimentError]:
    cfg = cfg or load_config()
    out: list[SentimentSource | SentimentError] = []
    for n in [x.strip().lower() for x in str(settings.sentiment_sources or "").split(",") if x.strip()]:
        try:
            if n == "stocktwits":
                out.append(StocktwitsSource(cfg["stocktwits"]["symbols"]))
            elif n == "reddit":
                r = cfg["reddit"]
                out.append(RedditSource(settings.reddit_client_id.get_secret_value(),
                                        settings.reddit_client_secret.get_secret_value(), r["subreddits"],
                                        r["must_mention"], r["user_agent"]))
        except SentimentError as exc:
            exc.message = f"{n}: {exc.message}"
            out.append(exc)
    return out


def _spam(posts: list[Post], cfg: dict[str, Any]) -> set[str]:
    sp = cfg["spam"]
    per_author: dict[str, int] = {}
    for p in posts:
        per_author[p.author] = per_author.get(p.author, 0) + 1
    bad = set()
    for p in posts:
        links = len(re.findall(r"https?://", p.text))
        tags = len(re.findall(r"\$[A-Za-z]{1,6}", p.text))
        if links > sp["max_links"] or tags > sp["max_cashtags"] or per_author[p.author] > sp["max_posts_per_author"]:
            bad.add(f"{p.source}:{p.post_id}")
    return bad


def store(sessions: sessionmaker[Session], posts: list[Post], now: datetime | None = None,
          cfg: dict[str, Any] | None = None) -> dict[str, int]:
    cfg = cfg or load_config()
    now = now or datetime.now(UTC)
    spam = _spam(posts, cfg)
    counts = {"new": 0, "duplicate": 0, "spam": 0, "already_stored": 0}
    with session_scope(sessions) as s:
        seen = {h for (h,) in s.execute(select(SentimentPostRow.text_hash).where(
            SentimentPostRow.status != "duplicate"))}
        for p in posts:
            key = f"{p.source}:{p.post_id}"[:80]
            if s.get(SentimentPostRow, key) is not None:
                counts["already_stored"] += 1
                continue
            h = text_hash(p.text)
            status = "spam" if key in spam else "duplicate" if h in seen else "ok"
            sc = score_text(p.text, p.tag)
            s.add(SentimentPostRow(key=key, source=p.source, post_id=p.post_id[:48],
                                   author=pseudonym(p.source, p.author), excerpt=p.text[:int(cfg["excerpt_chars"])],
                                   created_at=p.created_at, received_at=now, engagement=p.engagement,
                                   topic=p.topic[:24], label=label_of(sc, float(cfg["label_threshold"])), score=sc,
                                   status=status, text_hash=h))
            seen.add(h)
            counts["new" if status == "ok" else status] += 1
    return counts


def _write_status(status: dict[str, Any], path: Path = STATUS_FILE) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(status, default=str))
    except OSError:
        pass


def read_status(path: Path = STATUS_FILE) -> dict[str, Any]:
    try:
        return dict(json.loads(path.read_text()))
    except (OSError, ValueError):
        return {}


def refresh(sessions: sessionmaker[Session], sources: list[SentimentSource | SentimentError],
            now: datetime | None = None, status_path: Path = STATUS_FILE) -> dict[str, Any]:
    """Fetches every source. A refusal, a rate limit or an outage is recorded for that source; the others go on."""
    now = now or datetime.now(UTC)
    status: dict[str, Any] = {}
    for src in sources:
        if isinstance(src, SentimentError):
            status[src.message.split(":")[0]] = {"status": src.status, "error": src.message, "at": now.isoformat()}
            continue
        try:
            posts = src.fetch()
            status[src.name] = {"status": "ok", "fetched": len(posts), **store(sessions, posts, now),
                                "at": now.isoformat()}
        except SentimentError as exc:
            status[src.name] = {"status": exc.status, "error": exc.message, "at": now.isoformat()}
            log.warning("sentiment_source_failed", source=src.name, status=exc.status)
    _write_status(status, status_path)
    return status


def snapshot(sessions: sessionmaker[Session], now: datetime | None = None, cfg: dict[str, Any] | None = None,
             status: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    now = now or datetime.now(UTC)
    since = now - timedelta(hours=float(cfg["window_hours"]))
    with session_scope(sessions) as s:
        rows = list(s.scalars(select(SentimentPostRow).where(SentimentPostRow.created_at >= since)
                              .order_by(SentimentPostRow.created_at.desc())))
        ok = [r for r in rows if r.status == "ok"]
        n = len(ok)
        mean = round(sum(r.score for r in ok) / n, 3) if n else None
        by_label = {k: sum(1 for r in ok if r.label == k) for k in ("bullish", "bearish", "neutral")}
        by_source = {k: sum(1 for r in ok if r.source == k) for k in sorted({r.source for r in ok})}
        recent = [{"source": r.source, "post_id": r.post_id, "author": r.author, "excerpt": r.excerpt,
                   "created_at": r.created_at.isoformat() if r.created_at else None, "engagement": r.engagement,
                   "topic": r.topic, "label": r.label, "score": r.score, "status": r.status} for r in rows[:25]]
    small = n < int(cfg["min_sample"])
    return {
        "as_of": now.isoformat(), "window_hours": cfg["window_hours"], "sample_size": n,
        "excluded": {"duplicate": sum(1 for r in rows if r.status == "duplicate"),
                     "spam": sum(1 for r in rows if r.status == "spam")},
        "score": mean, "label": label_of(mean, float(cfg["label_threshold"])) if mean is not None else "no data",
        "by_label": by_label, "by_source": by_source, "small_sample": small,
        "sources": status if status is not None else read_status(),
        "recent": recent,
        "note": ("Public sentiment is observational context only: unverified opinions from a small, self-selected "
                 "group. It is never used to place or approve a trade." + (
                     f" Small sample ({n} posts, fewer than {cfg['min_sample']}): read with extra caution."
                     if small else "")),
    }
