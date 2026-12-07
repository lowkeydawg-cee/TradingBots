"""News stories and economic-calendar events for the Context tab.

Each item records title, publisher, source URL, publication (or scheduled) time, the time the app received it, the
topic, the source's reliability, the event status (scheduled / released / revised), actual, forecast and previous
values, impact, an optional AI summary, and whether it is verified.

- A repeat of the same story (same link, or the same headline from the same publisher) is a duplicate: counted,
  never stored twice.
- A calendar event whose actual, forecast or previous value changes is the SAME event, marked released/revised with
  the change kept in `revisions`.
- Verified = published by the institution itself (official), or the same headline carried by at least two different
  established publishers. Everything else is shown as unverified.
- `received_at` is when the app learned of it. Back-tests never use news text; scheduled events reach them only as
  blackout windows, whose times are known in advance.
News never places, changes or approves a trade.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import yaml
from defusedxml import ElementTree
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.context import point_in_time
from app.domain.models import NewsItemRow
from app.logging_config import get_logger
from app.settings import ROOT
from app.storage.database import session_scope

CONFIG = ROOT / "config" / "news_sources.yaml"
log = get_logger("news")
TOPICS = [("gold", ("gold", "xau", "bullion", "precious metal")),
          ("Fed / rates", ("fomc", "federal reserve", "federal funds", "interest rate", "rate decision", "powell")),
          ("inflation", ("cpi", "inflation", "pce", "consumer price", "producer price", "ppi")),
          ("jobs", ("payroll", "employment", "unemployment", "jobless", "nfp")),
          ("growth", ("gdp", "retail sales", "ism", "pmi")),
          ("US dollar", ("dollar", "treasury", "yield"))]


@lru_cache(maxsize=2)
def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text()))


@dataclass
class NewsItem:
    kind: str                                   # news | event
    title: str
    publisher: str
    url: str = ""
    published_at: datetime | None = None
    reliability: str = "unknown"
    impact: str = ""
    actual: str = ""
    forecast: str = ""
    previous: str = ""
    topic: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def topic_of(text: str) -> str:
    t = text.lower()
    for name, words in TOPICS:
        if any(w in t for w in words):
            return name
    return "general"


def key_of(item: NewsItem) -> str:
    if item.kind == "event":
        when = item.published_at.isoformat() if item.published_at else ""
        raw = f"event|{item.publisher}|{norm(item.title)}|{when}"
    elif item.url:
        raw = "url|" + item.url.strip().lower().split("#")[0].rstrip("/")
    else:
        raw = f"news|{item.publisher}|{norm(item.title)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:40]


def news_impact(topic: str, reliability: str) -> str:
    if topic in ("Fed / rates", "inflation", "jobs") and reliability == "official":
        return "high"
    if topic in ("gold", "Fed / rates", "inflation", "jobs"):
        return "medium"
    return "low"


@dataclass
class IngestResult:
    added: int = 0
    duplicates: int = 0
    revised: int = 0
    released: int = 0
    new_keys: list[str] = field(default_factory=list)


def ingest(sessions: sessionmaker[Session], items: list[NewsItem], now: datetime | None = None) -> IngestResult:
    now = now or datetime.now(UTC)
    res = IngestResult()
    with session_scope(sessions) as s:
        for it in items:
            k = key_of(it)
            row = s.get(NewsItemRow, k)
            if row is not None:
                if it.kind == "event":
                    _revise(row, it, now, res)
                else:
                    row.duplicates = (row.duplicates or 0) + 1
                    res.duplicates += 1
                continue
            if it.kind == "news":                     # same headline already stored from this publisher?
                same = s.scalars(select(NewsItemRow).where(NewsItemRow.kind == "news",
                                                           NewsItemRow.title == it.title.strip()[:2000])).all()
                if any(x.publisher == it.publisher for x in same):
                    first = next(x for x in same if x.publisher == it.publisher)
                    first.duplicates = (first.duplicates or 0) + 1
                    res.duplicates += 1
                    continue
            topic = it.topic or topic_of(it.title)
            row = NewsItemRow(key=k, kind=it.kind, title=it.title.strip()[:2000], publisher=it.publisher[:64],
                              url=it.url[:2000], published_at=it.published_at, received_at=now, topic=topic,
                              reliability=it.reliability, impact=it.impact or news_impact(topic, it.reliability),
                              event_status=("released" if it.actual else "scheduled") if it.kind == "event" else "",
                              actual=it.actual, forecast=it.forecast, previous=it.previous, ai_summary="",
                              verified=it.reliability == "official", duplicates=0, revisions=[])
            try:                                       # another refresh (worker or dashboard) may store it first
                with s.begin_nested():
                    s.add(row)
            except IntegrityError:
                res.duplicates += 1
                continue
            res.added += 1
            res.new_keys.append(k)
        _corroborate(s)
    return res


def _revise(row: NewsItemRow, it: NewsItem, now: datetime, res: IngestResult) -> None:
    changes = []
    for f in ("actual", "forecast", "previous"):
        old, new = getattr(row, f) or "", getattr(it, f) or ""
        if new and new != old:
            changes.append({"at": now.isoformat(), "field": f, "old": old, "new": new})
            setattr(row, f, new)
    if not changes:
        row.duplicates = (row.duplicates or 0) + 1
        res.duplicates += 1
        return
    first_actual = any(c["field"] == "actual" and not c["old"] for c in changes) and len(changes) == 1
    row.event_status = "released" if first_actual and row.event_status == "scheduled" else "revised"
    if row.event_status == "released":
        res.released += 1
    else:
        res.revised += 1
    row.revisions = list(row.revisions or []) + changes


def _corroborate(s: Session) -> None:
    """A headline carried by two or more different established publishers counts as verified."""
    rows = s.scalars(select(NewsItemRow).where(NewsItemRow.kind == "news", NewsItemRow.verified.is_(False))).all()
    by_title: dict[str, set[str]] = {}
    for r in s.scalars(select(NewsItemRow).where(NewsItemRow.kind == "news")).all():
        if r.reliability in ("official", "established"):
            by_title.setdefault(norm(r.title), set()).add(r.publisher)
    for r in rows:
        if len(by_title.get(norm(r.title), set())) >= 2:
            r.verified = True


# --- adapters -----------------------------------------------------------------------------------------------------
def calendar_items(payload: list[dict[str, Any]], cfg: dict[str, Any]) -> list[NewsItem]:
    out = []
    countries = {c.upper() for c in cfg.get("countries", ["USD"])}
    impacts = {i.lower() for i in cfg.get("impacts", ["High"])}
    for e in payload:
        if str(e.get("country", "")).upper() not in countries or str(e.get("impact", "")).lower() not in impacts:
            continue
        try:
            t = datetime.fromisoformat(str(e["date"])).astimezone(UTC)
        except (KeyError, ValueError):
            continue
        title = f"{e.get('country', '')} {e.get('title', 'event')}".strip()
        out.append(NewsItem(kind="event", title=title, publisher=cfg.get("name", "calendar"), url=str(cfg["url"]),
                            published_at=t, reliability=cfg.get("reliability", "established"),
                            impact=str(e.get("impact", "")).lower(), actual=str(e.get("actual") or ""),
                            forecast=str(e.get("forecast") or ""), previous=str(e.get("previous") or ""),
                            topic=topic_of(title)))
    return out


def _when(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        return parsedate_to_datetime(text).astimezone(UTC)
    except (TypeError, ValueError):
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(UTC)
        except ValueError:
            return None


def feed_items(xml_text: str, name: str, reliability: str, limit: int = 30) -> list[NewsItem]:
    """RSS 2.0 or Atom. Parsed with defusedxml (no external entities, no entity expansion bombs)."""
    root = ElementTree.fromstring(xml_text)
    out: list[NewsItem] = []
    atom = "{http://www.w3.org/2005/Atom}"
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        if title:
            out.append(NewsItem(kind="news", title=title, publisher=name, url=(it.findtext("link") or "").strip(),
                                published_at=_when(it.findtext("pubDate")), reliability=reliability))
    for it in root.iter(f"{atom}entry"):
        title = (it.findtext(f"{atom}title") or "").strip()
        link = it.find(f"{atom}link")
        if title:
            out.append(NewsItem(kind="news", title=title, publisher=name,
                                url=(link.get("href", "") if link is not None else "").strip(),
                                published_at=_when(it.findtext(f"{atom}updated") or it.findtext(f"{atom}published")),
                                reliability=reliability))
    return out[:limit]


CALENDAR_STAMP = ROOT / "data" / "context" / "calendar_fetched.txt"


def _stamp_age(path: Path, now: datetime) -> float | None:
    try:
        return (now - datetime.fromisoformat(path.read_text().strip())).total_seconds()
    except (OSError, ValueError):
        return None


def _write_stamp(path: Path, now: datetime) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(now.isoformat())
    except OSError:
        pass


def refresh(sessions: sessionmaker[Session], client: httpx.Client | None = None,
            now: datetime | None = None, cfg: dict[str, Any] | None = None,
            stamp: Path = CALENDAR_STAMP) -> dict[str, Any]:
    cfg = cfg or load_config()
    cl = client or httpx.Client(timeout=20, headers={"User-Agent": "gold-app/1.0 (research dashboard)"},
                                follow_redirects=True)
    items: list[NewsItem] = []
    status: dict[str, str] = {}
    cal = cfg.get("calendar")
    clock = now or datetime.now(UTC)
    if cal:
        gap = float(cal.get("min_gap_minutes", 60)) * 60
        age = _stamp_age(stamp, clock)
        if age is not None and age < gap:      # the calendar refuses frequent calls; its data changes slowly
            status[cal["name"]] = f"skipped: fetched {int(age // 60)} min ago"
        else:
            try:
                r = cl.get(cal["url"])
                r.raise_for_status()
                items += calendar_items(r.json(), cal)
                status[cal["name"]] = "ok"
                _write_stamp(stamp, clock)
            except Exception as exc:  # a failing feed never stops the others
                status[cal["name"]] = f"error: {type(exc).__name__}"
    for f in cfg.get("feeds") or []:
        try:
            r = cl.get(f["url"])
            r.raise_for_status()
            items += feed_items(r.text, f["name"], f.get("reliability", "unknown"), int(cfg.get(
                "max_items_per_feed", 30)))
            status[f["name"]] = "ok"
        except Exception as exc:
            status[f["name"]] = f"error: {type(exc).__name__}"
    res = ingest(sessions, items, now)
    log.info("news_refresh", added=res.added, duplicates=res.duplicates, revised=res.revised, sources=status)
    return {"added": res.added, "duplicates": res.duplicates, "revised": res.revised, "released": res.released,
            "sources": status, "new_keys": res.new_keys}


def summarize(sessions: sessionmaker[Session], llm: Any, keys: list[str]) -> int:
    """One Claude call for a batch of new high-impact items (rate-limited in config/llm.yaml). Summaries are
    labelled AI-written; a failure leaves them empty and changes nothing else."""
    from app.llm.client import Purpose
    with session_scope(sessions) as s:
        rows = [r for k in keys if (r := s.get(NewsItemRow, k)) is not None and r.impact == "high"][:8]
        if not rows:
            return 0
        lines = [f"{i + 1}. [{r.publisher}] {r.title}" + (f" (actual {r.actual}, forecast {r.forecast}, previous "
                                                            f"{r.previous})" if r.kind == "event" else "")
                 for i, r in enumerate(rows)]
        prompt = ("For each numbered item about the US economy or gold, write one plain sentence on what it is and "
                  "why gold traders watch it. No predictions, no trading advice. Answer as the same numbered "
                  "list.\n\n" + "\n".join(lines))
        res = llm.ask(Purpose.NEWS_SUMMARY, prompt, subject=f"{len(rows)} news items")
        if not res.ok:
            return 0
        found = dict(re.findall(r"^\s*(\d+)[.)]\s*(.+)$", res.text, flags=re.M))
        n = 0
        for i, r in enumerate(rows):
            text = found.get(str(i + 1))
            if text:
                r.ai_summary = text.strip()[:600]
                n += 1
        return n


def latest(sessions: sessionmaker[Session], kind: str | None = None, n: int = 50) -> list[dict[str, Any]]:
    with session_scope(sessions) as s:
        q = select(NewsItemRow)
        if kind:
            q = q.where(NewsItemRow.kind == kind)
        q = q.order_by(NewsItemRow.published_at.desc().nulls_last(), NewsItemRow.received_at.desc()).limit(n)
        out = []
        for r in s.scalars(q):
            d = {c.name: getattr(r, c.name) for c in NewsItemRow.__table__.columns}
            for k in ("published_at", "received_at"):
                d[k] = d[k].isoformat() if d[k] else None
            d["classification"] = "verified" if r.verified else "unverified"
            if r.kind == "event":
                d["first_known"] = point_in_time.first_known({**d, "received_at": r.received_at})
            out.append(d)
        return out
