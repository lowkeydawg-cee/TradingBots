"""Progress: the ladder's pass rules, alive lights, drift, the money view, the change log and the page."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

import gold as g
import gold_validate as gv
import mt5_gold
import progress as pg
from db_logger import SCHEMA as PAIRS_SCHEMA

NOW = 1_800_000_000.0
DAY = 86400.0


@pytest.fixture
def dbs(tmp_path, monkeypatch):
    gold_db, pairs_db = str(tmp_path / "gold.db"), str(tmp_path / "pairs_bot.db")
    c = g.connect(gold_db)
    mt5_gold.ensure_schema(c)
    c.executescript(gv.SCHEMA)
    c.commit()
    c.close()
    p = sqlite3.connect(pairs_db)
    p.executescript(PAIRS_SCHEMA)
    p.close()
    env = {"GOLD_DB_PATH": gold_db, "PAIRS_DB_PATH": pairs_db, "PROGRESS_DB_PATH": str(tmp_path / "progress.db")}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return env


def gold_sql(env, sql, rows):
    c = sqlite3.connect(env["GOLD_DB_PATH"])
    c.executemany(sql, rows)
    c.commit()
    c.close()


def validation(env, win_rate=0.55, usd=2000.0, trades=60, source="mt5", tf="1h"):
    v = {"tf": tf, "source": source, "ts": NOW - 200 * DAY, "start": 0, "end": 1, "candles": 9000, "trades": trades,
         "win_rate": win_rate, "avg_r": 0.3, "usd": usd, "max_dd_usd": 400, "first_half_usd": usd / 2,
         "second_half_usd": usd / 2, "bands": {}, "verdict": "PASSES", "reason": ""}
    c = sqlite3.connect(env["GOLD_DB_PATH"])
    gv.save(c, v)
    c.commit()
    c.close()


def advice(env, n, start, step_days, wins_every=2, win=150.0, loss=-100.0, tf="1h"):
    rows = [(start + i * step_days * DAY, tf, "mt5", "BUY", 70, "won" if i % wins_every == 0 else "lost",
             win if i % wins_every == 0 else loss, start + i * step_days * DAY) for i in range(n)]
    gold_sql(env, "INSERT INTO gold_advice (ts, tf, source, action, score, result, usd, closed_ts) "
                  "VALUES (?,?,?,?,?,?,?,?)", rows)


def alive(env, ts=NOW - 60):
    gold_sql(env, "INSERT OR REPLACE INTO gold_heartbeat VALUES (1, ?, 'mt5', '')", [(ts,)])


def by_key(env):
    return {b.key: b for b in pg.board(env, now=NOW)}


def test_nothing_running_and_untested_gold_stays_on_step_one(dbs):
    b = by_key(dbs)
    assert b["gold"].step == 1 and not b["gold"].alive and not b["gold"].tested_lost
    assert "Not tested" in b["gold"].why_not
    assert b["pairs"].tested_lost and b["longonly"].tested_lost      # the recorded November tests lost money


def test_simulated_validation_never_counts_as_a_test(dbs):
    validation(dbs, source="sim")
    assert by_key(dbs)["gold"].step == 1


def test_passing_test_running_and_ten_trades_is_step_three(dbs):
    validation(dbs)
    alive(dbs)
    advice(dbs, 12, NOW - 20 * DAY, 1)
    gold = by_key(dbs)["gold"]
    assert gold.step == 3 and gold.alive
    assert "days" in gold.why_not and "trades" in gold.why_not


def test_not_running_stops_at_step_two_even_with_trades(dbs):
    validation(dbs)
    alive(dbs, ts=NOW - 3600)                                      # gold may be quiet 15 minutes at most
    advice(dbs, 12, NOW - 20 * DAY, 1)
    gold = by_key(dbs)["gold"]
    assert gold.step == 2 and gold.why_not == "Not running right now."


def test_ninety_profitable_days_is_step_four_and_real_money_is_never_automatic(dbs):
    validation(dbs)
    alive(dbs)
    advice(dbs, 40, NOW - 95 * DAY, 2)
    gold = by_key(dbs)["gold"]
    assert gold.step == 4
    assert "your decision" in gold.why_not


def test_a_deep_drop_blocks_step_four(dbs):
    validation(dbs)
    alive(dbs)
    advice(dbs, 40, NOW - 95 * DAY, 2, wins_every=2, win=900.0, loss=-1200.0)
    gold = by_key(dbs)["gold"]
    assert gold.step == 3 and "worst drop" in gold.why_not


def test_live_winning_far_less_than_the_past_test_is_drift(dbs):
    validation(dbs, win_rate=0.6)
    alive(dbs)
    advice(dbs, 30, NOW - 40 * DAY, 1, wins_every=5, win=600.0)    # wins 20% live against 60% in the test
    gold = by_key(dbs)["gold"]
    assert "20%" in gold.drift and "60%" in gold.drift
    assert gold.step == 3 and "drifting" in gold.why_not


def test_metatrader_trades_replace_paper_advice_once_there_are_any(dbs):
    advice(dbs, 5, NOW - 5 * DAY, 1)
    assert by_key(dbs)["gold"].trades.source == "advice followed on paper"
    gold_sql(dbs, "INSERT INTO gold_trades (ticket, tf, side, status, profit, closed_ts) VALUES (?,?,?,?,?,?)",
             [(1, "1h", "BUY", "closed", 42.0, NOW - DAY)])
    t = by_key(dbs)["gold"].trades
    assert t.source == "demo account trades" and t.usd == [42.0]


def test_only_gold_timeframes_that_passed_their_test_count_on_the_ladder(dbs):
    validation(dbs, tf="1D", source="yahoo")                       # daily made money on past prices
    validation(dbs, tf="5m", source="yahoo", usd=-6952.0)          # 5-minute lost: information only
    alive(dbs)
    advice(dbs, 12, NOW - 20 * DAY, 1, tf="5m", wins_every=99)     # losing 5m advice must not count
    gold = by_key(dbs)["gold"]
    assert gold.trades.n == 0 and gold.step == 2 and "1D only" in gold.trades.source
    advice(dbs, 12, NOW - 30 * DAY, 2, tf="1D")
    gold = by_key(dbs)["gold"]
    assert gold.trades.n == 12 and gold.step == 3


def test_recorded_test_moves_pairs_up(dbs):
    pg.record_test(dbs["PROGRESS_DB_PATH"], "pairs", "US stocks, 1 year", 80, 1500.0, 0.58)
    pairs = by_key(dbs)["pairs"]
    assert pairs.step == 2 and not pairs.tested_lost


def test_money_view_adds_every_bot_with_today_and_worst_drop(dbs):
    advice(dbs, 2, NOW - 3 * DAY, 1, wins_every=1, win=100.0)       # +100, +100
    p = sqlite3.connect(dbs["PAIRS_DB_PATH"])
    p.execute("INSERT INTO shadow_trades (pair, grade, direction, opened_at, entry_z, qty_a, qty_b, entry_a, entry_b, "
              "closed_at, net_pnl) VALUES ('KO/PEP','STRONG','LONG_SPREAD',0,2,1,1,1,1,?,-250)", (NOW - 60,))
    p.commit()
    p.close()
    m = pg.money(pg.board(dbs, now=NOW), now=NOW)
    assert m["total"] == pytest.approx(-50) and m["trades"] == 3
    assert m["today"] == pytest.approx(-250) and m["worst_drop"] == pytest.approx(250)
    assert m["by_bot"]["pairs"] == pytest.approx(-250)


def test_change_log_compares_the_week_before_and_after(dbs):
    advice(dbs, 6, NOW - 7 * DAY, 1, wins_every=99, loss=-50.0)     # first one wins: the week before is mixed
    advice(dbs, 6, NOW + DAY / 2, 1, wins_every=1, win=80.0)
    bots = pg.board(dbs, now=NOW)
    log = pg.change_log([(NOW, "Better stops"), (NOW - 100 * DAY, "Old change")], bots)
    assert log[0]["verdict"] == "Helped" and log[0]["n_after"] == 6
    assert log[1]["verdict"].startswith("Not enough")


def test_merges_reads_pull_request_titles_from_git():
    found = pg.merges(limit=3)
    assert all(isinstance(t, float) and title for t, title in found)


def test_watchdog_ping_only_goes_to_https():
    assert pg.ping("http://example.com") is False
    assert pg.ping("") is False


def test_heartbeat_warns_once_when_the_gold_desk_goes_quiet(dbs):
    from heartbeat import Heartbeat, gold_seen

    class Phone:
        def __init__(self):
            self.sent = []

        async def send(self, text):
            self.sent.append(text)

    phone = Phone()
    alive(dbs, ts=1000.0)
    hb = Heartbeat(dbs["GOLD_DB_PATH"], phone, stale_minutes=20, reader=gold_seen, label="Gold desk")
    assert asyncio.run(hb.check(now=1000.0 + 25 * 60)).startswith("DOWN")
    asyncio.run(hb.check(now=1000.0 + 35 * 60))
    assert len(phone.sent) == 1 and phone.sent[0].startswith("Gold desk stopped")
    alive(dbs, ts=5000.0)
    assert asyncio.run(hb.check(now=5060.0)).startswith("ok")
    assert phone.sent[-1] == "Gold desk is scanning again."


def test_progress_page_renders(dbs, monkeypatch):
    from streamlit.testing.v1 import AppTest
    validation(dbs)
    alive(dbs, ts=__import__("time").time())
    advice(dbs, 12, __import__("time").time() - 20 * DAY, 1)
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "pages" / "0_Progress.py"),
                           default_timeout=60).run()
    assert not at.exception
    assert [s.value for s in at.subheader] == ["The ladder", "Expected vs actual", "All bots together, demo money",
                                              "Changes and whether they helped"]
    assert any("Gold app" in m.value and "pg-cell on" in m.value for m in at.markdown)


def test_empty_db_paths_in_env_mean_the_defaults(monkeypatch, tmp_path):
    # .env.example ships GOLD_DB_PATH= empty; that must mean gold.db, never "" (the current folder)
    for k in ("GOLD_DB_PATH", "PAIRS_DB_PATH", "PROGRESS_DB_PATH"):
        monkeypatch.setenv(k, "")
    p = pg.paths()
    assert p["gold"].endswith("gold.db") and p["pairs"].endswith("pairs_bot.db") and p["progress"].endswith("progress.db")
    import gold_watch
    assert gold_watch.db_path().endswith("gold.db")
    from heartbeat import gold_seen, last_scan
    monkeypatch.chdir(tmp_path)
    assert gold_seen("") is None and last_scan("") is None and gold_seen(str(tmp_path)) is None


def test_placeholder_alpaca_keys_mean_keyless_crypto_prices():
    from watcher import real_keys
    assert not real_keys("PK...", "...") and not real_keys("", "") and not real_keys("PKABC", "x")
    assert real_keys("PKABCDEFGHIJ1234", "s3cr3tS3cr3tS3cr3t")


def test_gold_app_worker_counts_as_alive(dbs, monkeypatch, tmp_path):
    from datetime import UTC, datetime

    from heartbeat import gold_app_or_desk_seen
    beat = tmp_path / "worker_heartbeat.txt"
    beat.write_text(datetime(2026, 12, 6, 12, 0, tzinfo=UTC).isoformat() + "\n")
    monkeypatch.setenv("GOLD_APP_HEARTBEAT", str(beat))
    t = datetime(2026, 12, 6, 12, 0, tzinfo=UTC).timestamp()
    assert pg.gold_app_seen() == t and pg.last_seen(pg.paths())["gold"] == t
    assert gold_app_or_desk_seen(dbs["GOLD_DB_PATH"]) == t
    beat.write_text("garbage")
    assert pg.gold_app_seen() is None
