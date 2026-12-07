"""Point-in-time news: a back-test only knows what the app knew at each decision time (no hindsight)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtesting.experiment import _news
from app.context import news, point_in_time
from app.domain.enums import Decision, Granularity
from app.risk.news_blackout import NewsBlackout, Window

CPI = datetime(2026, 12, 10, 13, 30, tzinfo=UTC)          # scheduled release time
SEEN = CPI - timedelta(days=3)                            # when the app first received the calendar entry


def _cpi(actual: str = "", forecast: str = "0.3%") -> news.NewsItem:
    return news.NewsItem(kind="event", title="USD CPI m/m", publisher="calendar", url="https://example.test/cal",
                         published_at=CPI, reliability="established", impact="high", actual=actual,
                         forecast=forecast, previous="0.2%")


def _yaml(tmp: Path) -> Path:
    p = tmp / "blackouts.yaml"
    p.write_text("recurring: []\nevents: []\nstored_events: {enabled: true, impacts: [high], minutes_before: 30, "
                 "minutes_after: 60}\n")
    return p


def test_event_window_is_invisible_before_it_was_known() -> None:
    w = Window("CPI", CPI - timedelta(minutes=30), CPI + timedelta(minutes=60), known_from=CPI + timedelta(hours=2))
    b = NewsBlackout([], [w])
    assert b.active(CPI) is None                            # learned of it only afterwards: no hindsight
    assert b.upcoming(CPI - timedelta(hours=5)) == []
    early = NewsBlackout([], [Window("CPI", w.start, w.end, known_from=SEEN)])
    assert early.active(CPI) is not None and early.upcoming(CPI - timedelta(hours=5))


def test_values_are_rebuilt_as_they_stood_at_each_moment(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    news.ingest(c.sessions, [_cpi()], now=SEEN)
    news.ingest(c.sessions, [_cpi(actual="0.4%")], now=CPI + timedelta(minutes=1))
    news.ingest(c.sessions, [_cpi(actual="0.5%")], now=CPI + timedelta(days=30))        # later revision
    row = news.latest(c.sessions, "event")[0]
    assert row["actual"] == "0.5%" and row["event_status"] == "revised"
    assert row["first_known"]["actual"] == "" and row["first_known"]["forecast"] == "0.3%"
    assert point_in_time.value_at(row, "actual", SEEN - timedelta(seconds=1)) is None
    assert point_in_time.value_at(row, "actual", CPI) == ""
    assert point_in_time.value_at(row, "actual", CPI + timedelta(hours=1)) == "0.4%"     # never the revised value
    assert point_in_time.value_at(row, "actual", CPI + timedelta(days=31)) == "0.5%"


def test_backtest_blackout_uses_stored_events_from_first_known_time(make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    news.ingest(c.sessions, [_cpi()], now=SEEN)
    late = _cpi()
    late.title, late.published_at = "USD FOMC Statement", CPI + timedelta(days=1)
    news.ingest(c.sessions, [late], now=CPI + timedelta(days=1, hours=1))             # learned too late
    b = point_in_time.backtest_blackout(c.sessions, _yaml(tmp_path))
    assert b.active(CPI) is not None
    assert b.active(CPI + timedelta(days=1)) is None
    v = b.version()
    assert v["events_with_first_known_time"] == 2 and v["first_known_from"] == SEEN.isoformat()
    assert "none is guessed" in v["statement"] and len(v["hash"]) == 16
    assert point_in_time.backtest_blackout(None, _yaml(tmp_path)).version()["hash"] != v["hash"]


def test_backtest_blackout_ignores_the_weekly_calendar_file(tmp_path) -> None:  # type: ignore[no-untyped-def]
    csv = tmp_path / "calendar.csv"
    csv.write_text(f"time_utc,title,minutes_before,minutes_after\n{CPI.isoformat()},CPI,30,60\n")
    live = NewsBlackout.from_files(_yaml(tmp_path), csv)
    assert live.active(CPI) is not None                       # the live desk still uses it
    assert point_in_time.backtest_blackout(None, _yaml(tmp_path)).active(CPI) is None


def test_news_rule_reports_blocked_signals_separately() -> None:
    idx = pd.date_range(CPI - timedelta(hours=1), periods=4, freq="30min", tz=UTC)
    dec = pd.DataFrame({"decision": [Decision.BUY.value, Decision.SELL.value, Decision.NO_TRADE.value,
                                     Decision.BUY.value], "entry": [1.0, 1.0, np.nan, 1.0]}, index=idx)
    b = NewsBlackout([], [Window("CPI", CPI - timedelta(minutes=30), CPI + timedelta(minutes=60), known_from=SEEN)])
    out = _news(dec.copy(), Granularity.M30, b)
    assert out["decision"].tolist()[:3] == [Decision.NO_TRADE.value] * 3
    assert out.attrs["news_blocked_at"] == [str(idx[0]), str(idx[1])]   # the empty candle is not an opportunity
