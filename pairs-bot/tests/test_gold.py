"""Gold desk: prices, advice and its score, the 4-losses pause, news and calendar, the live pass and the page."""

import asyncio
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import gold as g
from gold_watch import GoldDesk


def candles(closes, freq="1h", spread=0.5):
    idx = pd.date_range("2026-11-01", periods=len(closes), freq=freq, tz="UTC")
    c = np.asarray(closes, float)
    return pd.DataFrame({"open": c, "high": c + spread, "low": c - spread, "close": c, "volume": 1.0}, index=idx)


def conn():
    return g.connect(":memory:")


class Quiet:
    def __init__(self):
        self.sent = []

    async def send(self, text):
        self.sent.append(text)


# -- prices -------------------------------------------------------------------------------------------------------
def test_oanda_candles_skip_the_one_still_forming():
    payload = {"candles": [
        {"time": "2026-12-01T10:00:00.000000000Z", "complete": True, "volume": 12,
         "mid": {"o": "2650.10", "h": "2655.00", "l": "2648.20", "c": "2652.40"}},
        {"time": "2026-12-01T11:00:00.000000000Z", "complete": False, "volume": 3,
         "mid": {"o": "2652.40", "h": "2653.00", "l": "2651.00", "c": "2652.00"}}]}
    df = g.parse_oanda(payload)
    assert len(df) == 1 and df["close"].iat[0] == 2652.40
    assert df.index[0] == pd.Timestamp("2026-12-01 10:00", tz="UTC")


def test_source_falls_back_to_simulated_without_keys():
    assert g.source_from_env({}).name == "yahoo"              # free, no account: the default
    assert g.source_from_env({"GOLD_SOURCE": "sim"}).name == "sim"
    assert g.source_from_env({"OANDA_TOKEN": "x"}).name == "oanda"


def test_sim_prices_end_on_a_closed_candle():
    df = g.SimGold(end=pd.Timestamp("2026-12-03 08:37", tz="UTC")).candles("1h", 300)
    assert len(df) == 300 and df.index[-1] + pd.Timedelta(hours=1) <= pd.Timestamp("2026-12-03 08:37", tz="UTC")


# -- advice and its score -----------------------------------------------------------------------------------------
def test_advice_waits_while_warming_up():
    a = g.advise(candles(np.linspace(2600, 2650, 100)), "1h")
    assert a.action == "WAIT" and "warming up" in a.reasons[0]


def test_strong_uptrend_with_a_good_record_gives_buy_with_stop_below_and_target_above():
    df = candles(2400 * np.exp(np.cumsum(np.full(400, 0.002) + 0.004 * np.sin(np.arange(400) / 3))), spread=3)
    hist = pd.DataFrame({"side": [1] * 40, "strength": [0.95] * 40, "result": ["won"] * 30 + ["lost"] * 10,
                         "r": [1.6] * 30 + [-1.0] * 10})
    a = g.advise(df, "1h", "oanda", hist=hist)
    assert a.action == "BUY" and a.score >= g.MIN_SCORE
    assert a.stop < a.price < a.target and a.cases == 40
    assert a.target - a.price == pytest.approx((a.price - a.stop) * g.TARGET_ATR / g.STOP_ATR, rel=1e-3)


def test_too_few_past_cases_caps_the_score_under_the_bar():
    df = candles(2400 * np.exp(np.cumsum(np.full(400, 0.002))), spread=3)
    hist = pd.DataFrame({"side": [1] * 5, "strength": [0.95] * 5, "result": ["won"] * 5, "r": [1.6] * 5})
    a = g.advise(df, "1h", hist=hist)
    assert a.action == "WAIT" and a.score < g.MIN_SCORE and any("not enough history" in r for r in a.reasons)


def test_big_announcement_makes_it_stand_aside():
    df = candles(2400 * np.exp(np.cumsum(np.full(400, 0.002))), spread=3)
    hist = pd.DataFrame({"side": [1] * 40, "strength": [0.95] * 40, "result": ["won"] * 40, "r": [1.6] * 40})
    a = g.advise(df, "1h", hist=hist, event="CPI m/m in 30 min")
    assert a.action == "WAIT" and a.reasons[0].startswith("standing aside")


def test_high_confidence_label_never_says_guaranteed():
    a = g.Advice(0, "1h", "sim", "BUY", 80, 1, 1, 0, 2)
    assert a.confidence == "high confidence" and "guarantee" not in a.confidence


def test_outcome_counts_the_stop_first_when_both_are_hit_in_one_candle():
    df = candles([100, 100, 100], spread=10)
    assert g.outcome(df, 0, 1, 100, 95, 105)[:2] == ("lost", -1.0)


# -- journal, track record and the 4-losses pause -------------------------------------------------------------------
def advice_row(ts, tf="1h", action="BUY", score=65):
    return g.Advice(ts, tf, "sim", action, score, 100, 100, 99, 102.5)


def finish(c, ts, r, tf="1h"):
    c.execute("UPDATE gold_advice SET result=?, r=? WHERE ts=? AND tf=?", ("won" if r > 0 else "lost", r, ts, tf))


def test_advice_is_saved_once_per_candle():
    c = conn()
    assert g.save_advice(c, advice_row(1000)) and not g.save_advice(c, advice_row(1000))


def test_evaluate_closes_a_buy_that_reached_its_target():
    c = conn()
    df = candles([100, 100, 103, 103], spread=0.2)
    ts = (df.index[0] + pd.Timedelta(hours=1)).timestamp()
    g.save_advice(c, g.Advice(ts, "1h", "sim", "BUY", 65, 100, 100, 99, 102.5))
    [(aid, res, r)] = g.evaluate(c, "1h", "sim", df)
    assert res == "won" and r == pytest.approx(2.5 - 2 * 2.0 / 1e4 * 100 / 1, rel=1e-6)
    assert c.execute("SELECT usd FROM gold_advice").fetchone()[0] == pytest.approx(r * g.RISK_USD, abs=0.01)


def test_four_losses_in_a_row_pause_then_a_good_setup_after_cooldown_resumes():
    c, hour = conn(), 3600
    for k in range(4):
        g.save_advice(c, advice_row(k * hour))
        finish(c, k * hour, -1.0)
    paused, note = g.guard(c, "1h", 10 * hour, 50)
    assert paused and "4 losses in a row" in note
    assert g.guard(c, "1h", 11 * hour, 90) == (True, None)                  # still cooling down
    assert g.guard(c, "1h", 17 * hour, 65) == (True, None)                  # cooled down, setup not good enough
    paused, note = g.guard(c, "1h", 17 * hour, g.RESUME_SCORE)
    assert not paused and "resumed" in note
    assert g.losing_streak(c, "1h") == 0                                     # old losses no longer count
    assert g.guard(c, "1h", 18 * hour, 50) == (False, None)


def test_a_win_breaks_the_streak_and_other_timeframes_are_separate():
    c, hour = conn(), 3600
    for k, r in enumerate([-1, -1, 2.5, -1, -1, -1]):
        g.save_advice(c, advice_row(k * hour))
        finish(c, k * hour, r)
    g.save_advice(c, advice_row(0, tf="4h"))
    finish(c, 0, -1.0, tf="4h")
    assert g.losing_streak(c, "1h") == 3 and g.losing_streak(c, "4h") == 1
    assert g.guard(c, "1h", 10 * hour, 50) == (False, None)


def test_manual_resume():
    c, hour = conn(), 3600
    for k in range(4):
        g.save_advice(c, advice_row(k * hour))
        finish(c, k * hour, -1.0)
    g.guard(c, "1h", 5 * hour, 0)
    g.request_resume(c, "1h")
    paused, note = g.guard(c, "1h", 5 * hour + 60, 0)
    assert not paused and "you resumed it" in note


def test_track_summary_groups_by_score_band():
    c = conn()
    for k, (score, r) in enumerate([(55, -1), (65, 2.5), (65, -1), (80, 2.5)]):
        g.save_advice(c, advice_row(k, score=score))
        finish(c, k, r)
    c.execute("UPDATE gold_advice SET usd = r * 100")
    t = g.track_summary(c).set_index("band")
    assert t.loc["60-74", "advice"] == 2 and t.loc["60-74", "right"] == 0.5 and t.loc["75+", "demo $"] == 250


# -- news and calendar ------------------------------------------------------------------------------------------------
def test_calendar_keeps_only_us_high_and_medium_events():
    payload = [
        {"title": "CPI m/m", "country": "USD", "date": "2026-12-10T08:30:00-05:00", "impact": "High",
         "forecast": "0.3%", "previous": "0.2%"},
        {"title": "Bank Holiday", "country": "USD", "date": "2026-12-10T00:00:00-05:00", "impact": "Holiday"},
        {"title": "ECB Rate", "country": "EUR", "date": "2026-12-10T07:45:00-05:00", "impact": "High"}]
    [e] = g.parse_calendar(payload)
    assert e["title"] == "CPI m/m" and e["ts"] == pd.Timestamp("2026-12-10 13:30", tz="UTC").timestamp()
    assert g.next_event([e], e["ts"] - 1800, "1h") == "CPI m/m in 30 min"
    assert g.next_event([e], e["ts"] - 3 * 3600, "1h") is None


def test_news_mood_from_headlines():
    xml = """<rss><channel>
      <item><title>Gold rises as Fed signals rate cut</title><link>https://a</link>
        <pubDate>Wed, 02 Dec 2026 10:00:00 GMT</pubDate></item>
      <item><title>Gold slumps as dollar gains</title><link>https://b</link>
        <pubDate>Wed, 02 Dec 2026 11:00:00 GMT</pubDate></item>
      <item><title>Central banks keep buying gold, safe haven demand</title><link>https://c</link>
        <pubDate>Wed, 02 Dec 2026 12:00:00 GMT</pubDate></item>
    </channel></rss>"""
    news = g.parse_news(xml)
    assert [n["mood"] > 0 for n in news] == [True, False, True] and news[1]["mood"] < 0
    now = pd.Timestamp("2026-12-02 13:00", tz="UTC").timestamp()
    assert 0 < g.news_mood(news, now) <= 1
    assert g.news_mood(news[:2], now) == 0.0                                  # too few headlines to say anything


def test_feed_with_entity_definitions_is_refused():
    with pytest.raises(Exception):
        g.parse_news('<!DOCTYPE x [<!ENTITY a "aaaa">]><rss><channel><item><title>&a;</title></item></channel></rss>')


# -- the live pass ------------------------------------------------------------------------------------------------------
def test_one_pass_on_simulated_prices_saves_advice_and_heartbeat():
    c, n = conn(), Quiet()
    desk = GoldDesk(c, g.SimGold(end=pd.Timestamp("2026-12-03 08:00", tz="UTC")), n, timeframes=("1h", "4h"),
                    fetch_news=False)
    now = pd.Timestamp("2026-12-03 08:01", tz="UTC").timestamp()
    asyncio.run(desk.step(now))
    rows = c.execute("SELECT tf, action FROM gold_advice ORDER BY tf").fetchall()
    assert [r[0] for r in rows] == ["1h", "4h"] and all(r[1] in ("BUY", "SELL", "WAIT") for r in rows)
    assert c.execute("SELECT source FROM gold_heartbeat").fetchone()[0] == "sim"
    asyncio.run(desk.step(now + 30))                                          # same candle: no new advice
    assert c.execute("SELECT COUNT(*) FROM gold_advice").fetchone()[0] == 2
    assert all("guarantee" not in t.replace("not guaranteed", "") for t in n.sent)


def test_big_event_alert_goes_out_once():
    c, n = conn(), Quiet()
    now = pd.Timestamp("2026-12-03 12:00", tz="UTC").timestamp()
    c.execute("INSERT INTO gold_events VALUES (?,?,?,?,?)", (now + 1800, "Non-Farm Employment Change", "High", "", ""))
    desk = GoldDesk(c, g.SimGold(end=pd.Timestamp("2026-12-03 12:00", tz="UTC")), n, timeframes=("1D",),
                    fetch_news=False)
    asyncio.run(desk.step(now))
    asyncio.run(desk.step(now + 60))
    assert sum("Non-Farm" in t for t in n.sent) == 1


# -- the page -------------------------------------------------------------------------------------------------------------
def test_gold_page_renders_from_the_database(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    db = str(tmp_path / "gold.db")
    c = g.connect(db)
    desk = GoldDesk(c, g.SimGold(end=pd.Timestamp("2026-12-03 08:00", tz="UTC")), Quiet(), fetch_news=False)
    asyncio.run(desk.step(pd.Timestamp("2026-12-03 08:01", tz="UTC").timestamp()))
    c.close()
    monkeypatch.setenv("GOLD_DB_PATH", db)
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "pages" / "2_Gold_desk.py"),
                           default_timeout=60).run()
    assert not at.exception
    assert any("Gold desk" in m.value for m in at.markdown)
    assert [t.label for t in at.tabs] == ["Track record", "Tested on past gold", "Big events", "Gold news",
                                          "All timeframes"]
    assert any("no demo account is connected" in m.value for m in at.markdown)  # no broker: never claims to trade


# -- validation on past gold -------------------------------------------------------------------------------------------
def test_replay_never_looks_ahead():
    import gold_validate as gv
    df = g.SimGold(seed=3, end=pd.Timestamp("2026-12-01", tz="UTC")).candles("1h", 3000)
    cut = 2200
    changed = df.copy()
    changed.iloc[cut:, :4] = changed.iloc[cut:, :4] * 0.7                 # rewrite the future
    a, b = gv.replay(df, "1h", 2.0), gv.replay(changed, "1h", 2.0)
    early = lambda t: t[t["i"] + g.HORIZON < cut][["i", "side", "score", "r"]].reset_index(drop=True)
    assert len(early(a)) > 20
    pd.testing.assert_frame_equal(early(a), early(b))


def test_replay_scores_match_the_live_rules_and_take_one_trade_at_a_time():
    import gold_validate as gv
    df = g.SimGold(seed=4).candles("4h", 2500)
    t = gv.replay(df, "4h", 2.0)
    assert len(t) > 10 and (t["score"] >= g.MIN_SCORE).all()
    assert t["i"].is_monotonic_increasing and t["i"].diff().dropna().min() >= 1


def test_validation_verdicts_and_saving(tmp_path):
    import gold_validate as gv
    base = {"trades": 100, "usd": 500.0, "first_half_usd": 200.0, "second_half_usd": 300.0,
            "bands": {"60-74": {"trades": 50, "avg_r": 0.2}, "75+": {"trades": 50, "avg_r": 0.3}}}
    assert gv.verdict(base)[0] == "PASSES"
    assert gv.verdict({**base, "trades": 12})[0] == "TOO FEW"
    assert gv.verdict({**base, "usd": -50.0})[0] == "LOSES"
    assert gv.verdict({**base, "first_half_usd": -10.0})[0] == "MIXED"
    assert gv.verdict({**base, "bands": {"60-74": {"trades": 50, "avg_r": 0.4}, "75+": {"trades": 50, "avg_r": 0.1}}})[0] == "PASSES*"
    db = str(tmp_path / "g.db")
    gv.main(["--source", "sim", "--timeframes", "4h", "--bars", "1500", "--db", db])
    c = g.connect(db)
    tf, verdict_, src = c.execute("SELECT tf, verdict, source FROM gold_validation").fetchone()
    assert tf == "4h" and src == "sim" and verdict_ in ("PASSES", "PASSES*", "MIXED", "LOSES", "TOO FEW")


def test_yahoo_candles_drop_the_forming_one_and_build_four_hour_candles():
    start = pd.Timestamp("2026-12-03 00:00", tz="UTC")
    ts = [int((start + pd.Timedelta(hours=h)).timestamp()) for h in range(9)]       # 00:00 ... 08:00
    payload = {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [{
        "open": [float(h) for h in range(9)], "high": [h + 0.5 for h in range(9)], "low": [h - 0.5 for h in range(9)],
        "close": [h + 0.2 for h in range(8)] + [None], "volume": [10] * 9}]}}]}}
    now = pd.Timestamp("2026-12-03 08:30", tz="UTC")
    one = g.parse_yahoo(payload, 60, now)
    assert len(one) == 8 and one.index[-1] == pd.Timestamp("2026-12-03 07:00", tz="UTC")   # 08:00 has no close
    four = g.parse_yahoo(payload, 240, now)
    assert list(four.index) == [pd.Timestamp("2026-12-03 00:00", tz="UTC"), pd.Timestamp("2026-12-03 04:00", tz="UTC")]
    assert four["open"].iat[0] == 0 and four["close"].iat[0] == pytest.approx(3.2) and four["high"].iat[1] == 7.5
    assert g.parse_yahoo({"chart": {"result": None}}, 60).empty
