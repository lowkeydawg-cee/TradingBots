"""Multi-source verification, news, public sentiment and trade ideas: the properties the brief asked to prove."""

from __future__ import annotations

import pathlib
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pandas as pd
import pytest
from sqlalchemy.orm import Session

from app.context import agreement, ideas, news, sentiment, verification
from app.context.sources import AlphaVantageSource, ExecutionSource, PriceSource, SourceSnapshot, TwelveDataSource
from app.domain.enums import Granularity
from app.market_data.base import CsvProvider
from app.workers import market_worker, signal_worker
from tests.integration.test_flow_and_api import _approved_cut

OPEN = datetime(2026, 12, 2, 15, 0, tzinfo=UTC)          # a Wednesday afternoon: market open


def snap(provider: str, role: str, mid: float | None, age: float = 5, status: str = "ok") -> SourceSnapshot:
    return SourceSnapshot(provider=provider, role=role, mid=mid, age_seconds=age, provider_status=status,
                          price_time=OPEN - timedelta(seconds=age), received_at=OPEN)


# --- agreement ------------------------------------------------------------------------------------------------------
def test_green_needs_fresh_agreeing_sources() -> None:
    ag = agreement.classify(snap("yahoo", "execution", 2650), [snap("twelvedata", "reference", 2651)],
                            ["twelvedata"], now=OPEN)
    assert ag.level == "GREEN" and ag.entries_allowed and ag.max_divergence_bp is not None


def test_stale_source() -> None:
    stale_exec = agreement.classify(snap("yahoo", "execution", 2650, age=3600),
                                    [snap("twelvedata", "reference", 2650)], ["twelvedata"], now=OPEN)
    assert stale_exec.level == "RED" and "stale" in stale_exec.reasons[0]
    stale_ref = agreement.classify(snap("yahoo", "execution", 2650), [snap("twelvedata", "reference", 2650,
                                                                           age=7200)], ["twelvedata"], now=OPEN)
    assert stale_ref.level == "YELLOW" and not stale_ref.entries_allowed


def test_missing_source() -> None:
    no_ref = agreement.classify(snap("yahoo", "execution", 2650), [], ["twelvedata"], now=OPEN)
    assert no_ref.level == "YELLOW" and any("no reading" in r for r in no_ref.reasons)
    none_configured = agreement.classify(snap("yahoo", "execution", 2650), [], [], now=OPEN)
    assert none_configured.level == "YELLOW"
    down = agreement.classify(snap("yahoo", "execution", None, status="error"),
                              [snap("twelvedata", "reference", 2650)], ["twelvedata"], now=OPEN)
    assert down.level == "RED"


def test_divergent_prices() -> None:
    cfg = agreement.load_config()
    a = 2650.0
    yellow = a * (1 + (cfg["green_bp"] + 10) / 10_000)
    red = a * (1 + (cfg["red_bp"] + 20) / 10_000)
    ex = snap("yahoo", "execution", a)
    assert agreement.classify(ex, [snap("twelvedata", "reference", yellow)], ["twelvedata"], now=OPEN).level \
        == "YELLOW"
    assert agreement.classify(ex, [snap("twelvedata", "reference", red)], ["twelvedata"], now=OPEN).level == "RED"
    # futures-vs-spot carry: a steady basis is removed once enough history exists; a jump on top still shows
    hist = {"twelvedata": [60.0] * 20}
    steady = a / (1 + 60 / 10_000)
    assert agreement.classify(ex, [snap("twelvedata", "reference", steady)], ["twelvedata"], hist,
                              now=OPEN).level == "GREEN"
    jump = steady * (1 - (cfg["red_bp"] + 20) / 10_000)
    assert agreement.classify(ex, [snap("twelvedata", "reference", jump)], ["twelvedata"], hist,
                              now=OPEN).level == "RED"


def test_prices_are_never_averaged() -> None:
    ag = agreement.classify(snap("yahoo", "execution", 2650), [snap("twelvedata", "reference", 2652),
                                                               snap("alphavantage", "reference", 2648)],
                            ["twelvedata", "alphavantage"], now=OPEN)
    d = ag.as_dict()
    assert "average" not in str(d).lower() and "mean" not in d
    assert d["sources"]["yahoo"]["mid"] == 2650           # the execution price stands as it is


# --- provider errors --------------------------------------------------------------------------------------------
def _client(status: int, body: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body)))


def test_provider_terms_and_rate_limit_errors() -> None:
    s = TwelveDataSource("td-key-123", client=_client(429, {"code": 429, "message": "You have run out of API "
                                                            "credits for the current minute"}))
    r = s.snapshot("reference")
    assert r.provider_status == "rate_limited" and not r.ok
    s = TwelveDataSource("td-key-123", client=_client(200, {"status": "error", "code": 403, "message":
                                                            "This symbol is available on the Pro plan"}))
    assert s.snapshot("reference").provider_status == "terms_restricted"
    av = AlphaVantageSource("av-key-999", client=_client(200, {"Information": "Thank you for using Alpha Vantage! "
                                                               "Our standard API rate limit is 25 requests per day."}))
    r = av.snapshot("reference")
    assert r.provider_status == "rate_limited" and "av-key-999" not in r.error_status
    av = AlphaVantageSource("av-key-999", client=_client(500, {}))
    r = av.snapshot("reference")
    assert r.provider_status == "error" and r.error_status == "HTTP 500"


def test_alpha_vantage_reads_bid_and_ask() -> None:
    body = {"Realtime Currency Exchange Rate": {"5. Exchange Rate": "2650.10", "6. Last Refreshed":
                                                "2026-12-02 14:59:00", "8. Bid Price": "2649.90",
                                                "9. Ask Price": "2650.30"}}
    r = AlphaVantageSource("k", client=_client(200, body)).snapshot("reference", lambda: OPEN)
    assert r.ok and r.bid == 2649.9 and r.ask == 2650.3 and r.mid == 2650.1 and r.age_seconds == 60


class FakeRef(PriceSource):
    def __init__(self, name: str, mid: float, when: datetime) -> None:
        self.name, self.mid, self.when = name, mid, when

    def _read(self) -> tuple[float | None, float | None, float, datetime | None]:
        return None, None, self.mid, self.when


# --- execution source and the RED gate, end to end ------------------------------------------------------------------
def _paper_container(candles, make_container, tmp_path):  # type: ignore[no-untyped-def]
    path, now, q = _approved_cut(candles, make_container, tmp_path)
    c = make_container(provider=CsvProvider(path, 0.35, Granularity.D), TRADING_MODE="paper", DEMO_TRADING="true",
                       TRADING_ENABLED=True, secondary=CsvProvider(path, 0.35, Granularity.D))
    c.provider.quote = lambda: (q, False)  # type: ignore[method-assign]
    market_worker.run_once(c)
    return c, now, q


def test_red_agreement_blocks_new_paper_trades(candles, make_container, tmp_path,  # type: ignore[no-untyped-def]
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(signal_worker, "AGREEMENT_GATE", True)
    c, now, q = _paper_container(candles, make_container, tmp_path)
    ag = verification.check(c, now, references=[FakeRef("twelvedata", q.mid * 1.05, now)])
    assert ag.level == "RED"
    out = signal_worker.run_once(c, now, q, assumed=False)
    assert out["risk"]["approved"] and out["state"] == "CANDIDATE_TRADE" and out["order"] is None
    assert c.executor.open_positions() == []  # type: ignore[union-attr]
    from app.reporting.trade_journal import safety_events
    assert any(e["kind"] == "data_quality_incident" for e in safety_events(c.sessions))


def test_execution_source_remains_the_demo_feed(candles, make_container, tmp_path,  # type: ignore[no-untyped-def]
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(signal_worker, "AGREEMENT_GATE", True)
    c, now, q = _paper_container(candles, make_container, tmp_path)
    ref_price = q.mid * 1.002                               # close enough for GREEN, but clearly different
    ag = verification.check(c, now, references=[FakeRef("twelvedata", ref_price, now)])
    assert ag.level == "GREEN" and ag.execution_provider == c.provider.name
    out = signal_worker.run_once(c, now, q, assumed=False)
    assert out["state"] == "PAPER_TRADE_APPROVED"
    fill = out["order"]["fill_price"]
    assert abs(fill - q.mid) < abs(fill - ref_price)        # filled off the execution quote, not the reference
    assert ExecutionSource(c.provider).name == c.provider.name


def test_ideas_and_sentiment_never_reach_trading_code() -> None:
    root = pathlib.Path(__file__).resolve().parents[2] / "app"
    trading = [*root.glob("strategy/**/*.py"), *root.glob("risk/*.py"), *root.glob("execution/*.py"),
               *root.glob("agents/*.py"), root / "workers" / "signal_worker.py"]
    for f in trading:
        text = f.read_text()
        for banned in ("app.context.ideas", "app.context.sentiment", "context import ideas", "import sentiment"):
            assert banned not in text, f"{f} imports {banned}"


# --- news -----------------------------------------------------------------------------------------------------------
def test_duplicate_news(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    a = news.NewsItem("news", "Fed holds rates steady", "Federal Reserve", "https://fed.example/a", OPEN,
                      "official")
    res = news.ingest(c.sessions, [a, a], OPEN)
    assert (res.added, res.duplicates) == (1, 1)
    same_title = news.NewsItem("news", "Fed holds rates steady", "Federal Reserve", "https://fed.example/b", OPEN,
                               "official")
    assert news.ingest(c.sessions, [same_title], OPEN).duplicates == 1
    rows = news.latest(c.sessions, "news")
    assert len(rows) == 1 and rows[0]["duplicates"] == 2 and rows[0]["classification"] == "verified"
    media = news.NewsItem("news", "Gold slips as dollar firms", "Some Wire", "https://wire.example/x", OPEN,
                          "established")
    news.ingest(c.sessions, [media], OPEN)
    assert next(r for r in news.latest(c.sessions, "news") if r["publisher"] == "Some Wire")["verified"] is False
    other = news.NewsItem("news", "Gold slips as dollar firms", "Other Wire", "https://other.example/y", OPEN,
                          "established")
    news.ingest(c.sessions, [other], OPEN)
    assert all(r["verified"] for r in news.latest(c.sessions, "news") if "Gold slips" in r["title"])


def test_news_insert_race_counts_as_duplicate(make_container) -> None:  # type: ignore[no-untyped-def]
    """A second refresh that stores the same item first (worker vs dashboard) is a duplicate, not a 500."""
    c = make_container()
    a = news.NewsItem("event", "Federal Funds Rate", "Calendar", "", OPEN, "established")
    real_get = Session.get

    def stale_get(self, *args, **kw):  # type: ignore[no-untyped-def]
        return None                    # the other refresh's row was not visible yet when this one looked

    news.ingest(c.sessions, [a], OPEN)
    Session.get = stale_get  # type: ignore[method-assign]
    try:
        res = news.ingest(c.sessions, [a], OPEN)
    finally:
        Session.get = real_get  # type: ignore[method-assign]
    assert (res.added, res.duplicates) == (0, 1)
    assert len(news.latest(c.sessions, "event")) == 1


def test_calendar_is_not_fetched_too_often(make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    hits = {"cal": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        hits["cal"] += 1
        return httpx.Response(200, json=[])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = {"calendar": {"name": "Cal", "url": "https://cal.example", "reliability": "established",
                        "countries": ["USD"], "impacts": ["High"], "min_gap_minutes": 60}, "feeds": []}
    stamp = tmp_path / "stamp.txt"
    assert news.refresh(c.sessions, client, OPEN, cfg, stamp)["sources"]["Cal"] == "ok"
    second = news.refresh(c.sessions, client, OPEN + timedelta(minutes=10), cfg, stamp)
    assert second["sources"]["Cal"].startswith("skipped") and hits["cal"] == 1
    news.refresh(c.sessions, client, OPEN + timedelta(minutes=61), cfg, stamp)
    assert hits["cal"] == 2


def test_revised_economic_events(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    cfg = {"name": "Calendar", "url": "https://cal.example", "reliability": "established", "countries": ["USD"],
           "impacts": ["High"]}
    base = {"title": "CPI m/m", "country": "USD", "date": "2026-12-10T08:30:00-05:00", "impact": "High",
            "forecast": "0.3%", "previous": "0.2%"}
    news.ingest(c.sessions, news.calendar_items([base], cfg), OPEN)
    ev = news.latest(c.sessions, "event")[0]
    assert ev["event_status"] == "scheduled" and ev["published_at"].startswith("2026-12-10T13:30")
    news.ingest(c.sessions, news.calendar_items([{**base, "actual": "0.4%"}], cfg), OPEN)
    ev = news.latest(c.sessions, "event")[0]
    assert ev["event_status"] == "released" and ev["actual"] == "0.4%"
    res = news.ingest(c.sessions, news.calendar_items([{**base, "actual": "0.5%", "previous": "0.1%"}], cfg), OPEN)
    ev = news.latest(c.sessions, "event")
    assert len(ev) == 1 and res.revised == 1
    assert ev[0]["event_status"] == "revised" and ev[0]["actual"] == "0.5%" and len(ev[0]["revisions"]) == 3
    assert {r["field"] for r in ev[0]["revisions"]} == {"actual", "previous"}


def test_rss_and_atom_feeds_parse() -> None:
    rss = ("<rss><channel><item><title>FOMC statement</title><link>https://fed.example/1</link>"
           "<pubDate>Wed, 02 Dec 2026 19:00:00 GMT</pubDate></item></channel></rss>")
    items = news.feed_items(rss, "Federal Reserve", "official")
    assert items[0].title == "FOMC statement" and items[0].published_at == datetime(2026, 12, 2, 19, tzinfo=UTC)
    assert news.topic_of(items[0].title) == "Fed / rates"
    atom = ('<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>CPI release</title>'
            '<link href="https://bls.example/cpi"/><updated>2026-12-10T13:30:00Z</updated></entry></feed>')
    assert news.feed_items(atom, "BLS", "official")[0].url == "https://bls.example/cpi"


# --- sentiment ------------------------------------------------------------------------------------------------------
def _posts(n: int, now: datetime) -> list[sentiment.Post]:
    return [sentiment.Post("stocktwits", str(i), f"user{i}", f"gold looks ready to rally {i}", now -
                           timedelta(minutes=i), i, "XAUUSD", "Bullish" if i % 2 else "") for i in range(n)]


def test_small_sample_is_flagged(make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    sentiment.store(c.sessions, _posts(5, OPEN), OPEN)
    snap_ = sentiment.snapshot(c.sessions, OPEN, status={})
    assert snap_["sample_size"] == 5 and snap_["small_sample"] is True
    assert "Small sample" in snap_["note"] and "never used to place" in snap_["note"]
    assert snap_["as_of"] == OPEN.isoformat()
    assert all(len(p["author"]) == 10 and not p["author"].startswith("user") for p in snap_["recent"])


def test_duplicate_and_spam_posts_are_excluded(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    ps = _posts(3, OPEN)
    ps.append(sentiment.Post("stocktwits", "99", "x", ps[0].text, OPEN, 0, "XAUUSD"))
    ps.append(sentiment.Post("stocktwits", "98", "y", "buy $A $B $C $D $E now", OPEN, 0, "XAUUSD"))
    counts = sentiment.store(c.sessions, ps, OPEN)
    assert counts == {"new": 3, "duplicate": 1, "spam": 1, "already_stored": 0}
    assert sentiment.snapshot(c.sessions, OPEN, status={})["sample_size"] == 3


def test_sentiment_provider_failure(make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    c = make_container()

    class Broken(sentiment.SentimentSource):
        name = "stocktwits"

        def fetch(self) -> list[sentiment.Post]:
            raise sentiment.SentimentError("terms_restricted", "HTTP 403")

    class Works(sentiment.SentimentSource):
        name = "reddit"

        def fetch(self) -> list[sentiment.Post]:
            return [sentiment.Post("reddit", "a1", "u", "gold breakout higher", OPEN, 3, "r/Gold")]

    status = sentiment.refresh(c.sessions, [Broken(), Works()], OPEN, tmp_path / "s.json")
    assert status["stocktwits"]["status"] == "terms_restricted" and status["reddit"]["status"] == "ok"
    snap_ = sentiment.snapshot(c.sessions, OPEN, status=status)
    assert snap_["sample_size"] == 1 and snap_["sources"]["stocktwits"]["status"] == "terms_restricted"
    st = sentiment.StocktwitsSource(["XAUUSD"], client=_client(429, {"errors": [{"message": "Rate limit"}]}))
    with pytest.raises(sentiment.SentimentError) as e:
        st.fetch()
    assert e.value.status == "rate_limited"


# --- trade ideas ----------------------------------------------------------------------------------------------------
def idea(**kw: Any) -> ideas.IdeaIn:
    base = {"direction": "BUY", "timeframe": "H1", "entry_low": 99.0, "entry_high": 101.0, "stop": 95.0,
            "target": 110.0, "thesis": "Holding the weekly low after CPI", "expires_at": OPEN + timedelta(days=2),
            "author": "Saint"}
    return ideas.IdeaIn(**{**base, **kw})


def _h1(rows: list[tuple[float, float, float, float]], start: datetime) -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(rows), freq="1h", tz="UTC")
    return pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close"])


def test_idea_validation() -> None:
    with pytest.raises(ValueError):
        idea(stop=102.0)
    with pytest.raises(ValueError):
        idea(direction="SELL")
    with pytest.raises(ValueError):
        idea(thesis="short")


def test_ideas_are_scored_and_tracked(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    win = ideas.add(c.sessions, idea(), OPEN)
    loss = ideas.add(c.sessions, idea(author="agent-smc", author_kind="agent", strategy="smc_balanced_v1"), OPEN)
    never = ideas.add(c.sessions, idea(entry_low=80, entry_high=81, stop=75, target=90), OPEN)
    df = _h1([(103, 104, 100.5, 102), (102, 111, 101, 110)], OPEN)
    loss_df = _h1([(103, 104, 100.5, 102), (101, 102, 94, 95)], OPEN)
    ideas.resolve(c.sessions, lambda g: df, OPEN + timedelta(hours=3))
    rows = {r["id"]: r for r in ideas.latest(c.sessions)}
    assert rows[win]["outcome"] == "WIN" and rows[win]["outcome_r"] > 0
    assert rows[never]["outcome"] == "WAITING"
    with pytest.raises(ValueError):
        ideas.add(c.sessions, idea(expires_at=OPEN - timedelta(hours=1)), OPEN)
    from app.domain.models import TradeIdeaRow
    from app.storage.database import session_scope
    with session_scope(c.sessions) as s:
        r = s.get(TradeIdeaRow, loss)
        r.outcome, r.entered_at = "WAITING", None
        ideas.resolve_one(r, loss_df, Granularity.H1, OPEN + timedelta(hours=3))
        assert r.outcome == "LOSS" and r.outcome_r == pytest.approx(-1.0)
    ideas.resolve(c.sessions, lambda g: df, OPEN + timedelta(days=3))
    assert {r["id"]: r for r in ideas.latest(c.sessions)}[never]["outcome"] == "EXPIRED_NO_ENTRY"
    perf = ideas.performance(c.sessions)
    saint = next(a for a in perf["by_author"] if a["name"] == "Saint (user)")
    assert saint["ideas"] == 2 and saint["scored"] == 1 and saint["never_entered"] == 1
    assert any(s["name"] == "smc_balanced_v1" for s in perf["by_strategy"])
    assert "never places" in perf["note"]
