"""Version 1.1: phone alerts, losing-streak pause, news calendar feed, spot prices, robustness, finish line."""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd
import pytest

from app.backtesting import robustness
from app.backtesting.engine import run_backtest
from app.domain.enums import Granularity
from app.domain.errors import DataQualityError
from app.market_data import calendar_feed
from app.market_data.stooq_adapter import parse_csv
from app.notify import Notifier
from app.reporting.evidence import finish_line
from app.risk.limits import load_instrument, load_limits
from app.risk.news_blackout import NewsBlackout
from app.risk.risk_engine import RiskEngine
from app.settings import ROOT
from app.storage.database import session_scope
from app.storage.repositories import BacktestRepository, Controls
from app.strategy.gold_breakout import BreakoutParams
from tests.safety.test_safety_rules import NOW, ctx, proposal

L = load_limits(ROOT / "config" / "risk.yaml")
I = load_instrument(ROOT / "config" / "instruments.yaml")  # noqa: E741


# --- settings --------------------------------------------------------------------------------------------------
def test_password_and_topic_are_borrowed_from_pairs_bot_env(make_settings, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    other = tmp_path / "pairs.env"
    other.write_text("DASHBOARD_PASSWORD='s3cret'\nNTFY_TOPIC=gold-xyz\n# comment\n")
    s = make_settings(SIBLING_ENV=str(other))
    assert s.dashboard_password.get_secret_value() == "s3cret"
    assert s.ntfy_topic.get_secret_value() == "gold-xyz"
    summary = str(s.safe_summary())
    assert summary.count("s3cret") == 0 and "gold-xyz" not in summary
    own = make_settings(SIBLING_ENV=str(other), GOLD_APP_PASSWORD="mine")
    assert own.dashboard_password.get_secret_value() == "mine"


# --- alerts ----------------------------------------------------------------------------------------------------
def test_notifier_without_topic_sends_nothing(make_settings) -> None:  # type: ignore[no-untyped-def]
    n = Notifier(make_settings())
    assert not n.enabled and n.send("t", "m") is False and n.sent == [("t", "m")]


def test_notifier_posts_to_the_topic_and_never_raises(make_settings) -> None:  # type: ignore[no-untyped-def]
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200)
    n = Notifier(make_settings(NTFY_TOPIC="topic1"), client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert n.send("Gold BUY", "entry 2000", priority="high", tags="chart")
    assert str(seen[0].url) == "https://ntfy.sh/topic1" and seen[0].headers["Title"] == "Gold BUY"
    assert seen[0].content == b"entry 2000"
    broken = Notifier(make_settings(NTFY_TOPIC="t"),
                      client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    assert broken.send("x", "y") is False


# --- losing-streak pause and dashboard pause ---------------------------------------------------------------------
@pytest.fixture
def engine() -> RiskEngine:
    return RiskEngine(L, I, NewsBlackout([], []))


def test_four_losses_in_a_row_pause_new_orders_then_expire(engine: RiskEngine) -> None:
    assert L.max_losing_streak == 4
    recent = ctx(losing_streak=4, last_loss_at=NOW - timedelta(days=1))
    d = engine.check(proposal(), recent)
    assert not d.approved and any("4 losses in a row" in r for r in d.reasons)
    assert engine.check(proposal(), ctx(losing_streak=3, last_loss_at=NOW)).approved
    old = ctx(losing_streak=4, last_loss_at=NOW - timedelta(days=L.streak_cooldown_bars + 1))
    assert engine.streak_pause_until(old) is None and engine.check(proposal(), old).approved


def test_dashboard_pause_blocks_new_orders(engine: RiskEngine) -> None:
    d = engine.check(proposal(), ctx(paused_by_user=True))
    assert not d.approved and any("paused from the dashboard" in r for r in d.reasons)


def test_controls_pause_switch_is_stored(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    with session_scope(c.sessions) as s:
        assert not Controls(s).paused()
        Controls(s).set(Controls.PAUSE, "true")
    with session_scope(c.sessions) as s:
        assert Controls(s).paused()


def test_backtest_applies_the_same_streak_pause(candles: pd.DataFrame) -> None:
    free = run_backtest(candles, Granularity.D, L.model_copy(update={"max_losing_streak": 10_000}), I,
                        BreakoutParams())
    strict = run_backtest(candles, Granularity.D,
                          L.model_copy(update={"max_losing_streak": 1, "streak_cooldown_bars": 60}), I,
                          BreakoutParams())
    assert len(strict.trades) < len(free.trades)


# --- news calendar feed ------------------------------------------------------------------------------------------
FEED = [
    {"title": "CPI m/m", "country": "USD", "date": "2026-12-10T08:30:00-05:00", "impact": "High"},
    {"title": "FOMC Statement", "country": "USD", "date": "2026-12-16T14:00:00-05:00", "impact": "High"},
    {"title": "German ZEW", "country": "EUR", "date": "2026-12-10T05:00:00-05:00", "impact": "High"},
    {"title": "Retail sales", "country": "USD", "date": "2026-12-11T08:30:00-05:00", "impact": "Medium"},
    {"title": "broken", "country": "USD", "date": "soon", "impact": "High"},
]


def test_calendar_keeps_high_impact_usd_events_with_wider_fed_window() -> None:
    rows = calendar_feed.high_impact_usd(FEED)
    assert [r["title"] for r in rows] == ["CPI m/m", "FOMC Statement"]
    assert rows[0]["time_utc"] == "2026-12-10T13:30:00Z" and rows[0]["minutes_after"] == "60"
    assert rows[1]["minutes_after"] == "90"


def test_calendar_merge_drops_old_and_duplicate_events(tmp_path: Path) -> None:
    path = tmp_path / "calendar.csv"
    now = datetime(2026, 12, 9, tzinfo=UTC)
    old = {"time_utc": "2026-11-01T13:30:00Z", "title": "old", "minutes_before": "30", "minutes_after": "60"}
    assert calendar_feed.merge(path, [old], now) == 0
    rows = calendar_feed.high_impact_usd(FEED)
    assert calendar_feed.merge(path, rows, now) == 2
    assert calendar_feed.merge(path, rows, now) == 2
    with open(path, newline="") as fh:
        assert [r["title"] for r in csv.DictReader(fh)] == ["CPI m/m", "FOMC Statement"]


def test_calendar_refresh_failure_returns_none(tmp_path: Path) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    assert calendar_feed.refresh(tmp_path / "c.csv", client) is None
    ok = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=FEED)))
    assert calendar_feed.refresh(tmp_path / "c.csv", ok, datetime(2026, 12, 9, tzinfo=UTC)) == 2


# --- spot prices -------------------------------------------------------------------------------------------------
def test_stooq_csv_is_parsed_and_errors_are_clear() -> None:
    df = parse_csv("Date,Open,High,Low,Close\n2024-01-03,2040,2050,2030,2045\n2024-01-02,2060,2065,2035,2041\n")
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.is_monotonic_increasing and df["close"].iloc[-1] == 2045
    with pytest.raises(DataQualityError):
        parse_csv("No data")


# --- robustness and finish line ----------------------------------------------------------------------------------
def test_robustness_report_has_a_verdict_and_full_grid(candles: pd.DataFrame) -> None:
    rep = robustness.report(candles, Granularity.D, L, I)
    assert rep["verdict"] in ("STURDY", "SHAKY", "FRAGILE")
    assert len(rep["grid"]) == 48 and 0 <= rep["share_profitable"] <= 1
    assert rep["worst_pnl"] <= rep["median_pnl"] <= rep["best_pnl"]
    assert robustness.luck_test(pd.Series([10.0] * 30)) == 0.0
    assert robustness.luck_test(pd.Series([-10.0] * 30)) == 1.0


def test_finish_line_starts_unproven_and_reads_saved_runs(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    fl = finish_line(c.sessions)
    assert not fl["proven"] and fl["done"] == 0 and fl["total"] == 5
    with session_scope(c.sessions) as s:
        t = datetime(2020, 1, 1, tzinfo=UTC)
        BacktestRepository(s).save(Granularity.D, "gold_breakout", {}, {"verdict": "PASSES", "win_rate": 0.5}, t, t)
        BacktestRepository(s).save(Granularity.D, "robustness", {}, {"verdict": "SHAKY"}, t, t)
    checks = {x["name"]: x for x in finish_line(c.sessions)["checks"]}
    assert checks["Daily backtest verdict"]["ok"] and not checks["Robustness check"]["ok"]
    assert checks["Robustness check"]["have"] == "SHAKY"


# --- 1.2 fixes ---------------------------------------------------------------------------------------------------
def _chart(step_days: int, n: int = 400) -> dict:
    t0 = 946_684_800                                     # 2000-01-01
    ts = [t0 + i * step_days * 86_400 for i in range(n)]
    q = {"open": [1.0] * n, "high": [2.0] * n, "low": [0.5] * n, "close": [1.5] * n, "volume": [0] * n}
    return {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [q]}}]}}


def test_full_daily_history_asks_for_dates_not_range_max() -> None:
    from app.market_data.yahoo_adapter import YahooGold
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=_chart(1))
    df = YahooGold("GC=F", 0.35, client=httpx.Client(transport=httpx.MockTransport(handler))).full_history(
        Granularity.D)
    assert len(df) > 300
    assert seen[0].url.params["period1"] == "0" and "range" not in seen[0].url.params
    monthly = YahooGold("GC=F", 0.35, client=httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_chart(30)))))
    with pytest.raises(DataQualityError, match="30-day bars"):
        monthly.full_history(Granularity.D)


def test_dashboard_socket_takes_ipv4() -> None:
    import socket
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from serve import dual_stack_socket
    srv = dual_stack_socket(0)
    try:
        port = srv.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            pass
        if srv.family == socket.AF_INET6:
            assert srv.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY) == 0
    finally:
        srv.close()
