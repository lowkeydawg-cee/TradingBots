"""MetaTrader 5 link, tested against a fake terminal (the real MetaTrader5 package only runs on Windows)."""

import asyncio
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

import gold as g
import mt5_gold as mg
from gold_watch import GoldDesk

OFFSET = 2 * 3600                                    # broker server clock UTC+2, like most MT5 brokers


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_TRADE_MODE_REAL = 0, 2
    TIMEFRAME_M5, TIMEFRAME_M15, TIMEFRAME_H1, TIMEFRAME_H4, TIMEFRAME_D1 = 5, 15, 16385, 16388, 16408
    ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1
    TRADE_ACTION_DEAL, ORDER_TIME_GTC = 1, 0
    ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 1, 2
    TRADE_RETCODE_DONE, TRADE_RETCODE_PLACED = 10009, 10008
    DEAL_ENTRY_IN, DEAL_ENTRY_OUT, DEAL_ENTRY_OUT_BY = 0, 1, 3

    def __init__(self, demo=True, symbol="XAUUSD.m", bid=2650.0):
        self.demo, self.sym, self.bid = demo, symbol, bid
        self.positions, self.deals, self.sent, self.next_ticket = [], [], [], 5000
        self.minutes = {self.TIMEFRAME_M5: 5, self.TIMEFRAME_M15: 15, self.TIMEFRAME_H1: 60, self.TIMEFRAME_H4: 240,
                        self.TIMEFRAME_D1: 1440}

    def initialize(self, *a, **k):
        return True

    def last_error(self):
        return (1, "fake")

    def symbol_info(self, name):
        if name != self.sym:
            return None
        return NS(name=name, digits=2, point=0.01, trade_stops_level=10, volume_min=0.01, volume_max=50.0,
                  volume_step=0.01, filling_mode=2)

    def symbol_select(self, name, on):
        return name == self.sym

    def symbols_get(self, pattern):
        return (NS(name=self.sym),)

    def symbol_info_tick(self, name):
        return NS(time=int(time.time()) + OFFSET, bid=self.bid, ask=self.bid + 0.3)

    def account_info(self):
        return NS(login=123456, server="Broker-Demo", company="Broker", currency="USD", balance=10_000.0,
                  equity=10_050.0, profit=50.0, margin_free=9_000.0, leverage=100,
                  trade_mode=self.ACCOUNT_TRADE_MODE_DEMO if self.demo else self.ACCOUNT_TRADE_MODE_REAL)

    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        m = self.minutes[timeframe] * 60
        now = int(time.time()) + OFFSET
        last_closed_start = now // m * m - m * start
        t = last_closed_start - m * np.arange(count)[::-1]
        c = 2650 + np.cumsum(np.sin(np.arange(count) / 7))
        dt = [("time", "<i8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"), ("close", "<f8"),
              ("tick_volume", "<u8"), ("spread", "<i4"), ("real_volume", "<u8")]
        out = np.zeros(count, dtype=dt)
        out["time"], out["open"], out["close"] = t, c, c
        out["high"], out["low"], out["tick_volume"] = c + 1, c - 1, 100
        return out

    def order_calc_profit(self, order_type, symbol, volume, price_open, price_close):
        direction = 1 if order_type == self.ORDER_TYPE_BUY else -1
        return direction * (price_close - price_open) * 100 * volume       # 100 oz per lot

    def positions_get(self, symbol=None, ticket=None):
        return tuple(p for p in self.positions if ticket is None or p.ticket == ticket)

    def order_send(self, req):
        self.sent.append(req)
        if "position" in req:                                   # closing an open position
            self.positions = [p for p in self.positions if p.ticket != req["position"]]
            return NS(retcode=self.TRADE_RETCODE_DONE, order=0, deal=2, price=req["price"], comment="closed")
        self.next_ticket += 1
        self.positions.append(NS(ticket=self.next_ticket, magic=req["magic"], profit=0.0, sl=req["sl"], tp=req["tp"],
                                 type=req["type"], volume=req["volume"]))
        return NS(retcode=self.TRADE_RETCODE_DONE, order=self.next_ticket, deal=1, price=req["price"], comment="done")

    def close(self, ticket, profit, price):
        self.positions = [p for p in self.positions if p.ticket != ticket]
        now = int(time.time()) + OFFSET
        self.deals += [NS(position_id=ticket, entry=self.DEAL_ENTRY_IN, profit=0.0, commission=-3.5, swap=0.0,
                          time=now - 600, price=2650.0),
                       NS(position_id=ticket, entry=self.DEAL_ENTRY_OUT, profit=profit, commission=-3.5, swap=0.0,
                          time=now, price=price)]

    def history_deals_get(self, position=None, **k):
        return tuple(d for d in self.deals if d.position_id == position)


def link(**kw):
    return mg.MT5Gold(mt5=FakeMT5(**kw))


def db():
    c = g.connect(":memory:")
    mg.ensure_schema(c)
    return c


def buy(tf="1h", score=72):
    return g.Advice(time.time(), tf, "mt5", "BUY", score, 2650.0, 2650.0, 2635.0, 2675.0, ["test"])


def test_finds_the_brokers_gold_symbol_name():
    assert link(symbol="XAUUSD.m").symbol == "XAUUSD.m"
    assert link(symbol="XAUUSDx").symbol == "XAUUSDx"         # found through the *XAU* search fallback


def test_candles_are_closed_ones_in_utc():
    df = link().candles("1h", 300)
    assert len(df) == 300 and str(df.index.tz) == "UTC"
    assert df.index[-1] + pd.Timedelta(hours=1) <= pd.Timestamp.now(tz="UTC")       # forming candle skipped
    assert df.index[-1] > pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=2.1)       # server clock offset removed


def test_lot_size_risks_about_the_set_dollars():
    assert mg.lot_size(100, 1500, 0.01, 50, 0.01) == 0.06          # $15 stop on 1 lot of 100 oz = $1,500
    assert mg.lot_size(100, 15_000, 0.01, 50, 0.01) == 0.01        # min lot risks $150: allowed (under 2x)
    assert mg.lot_size(100, 50_000, 0.01, 50, 0.01) == 0.0         # min lot would risk $500: skip


def test_demo_trade_has_stop_target_and_size():
    t, c = link(), db()
    msg = t.open_trade(c, buy(), 1, 100, 3)
    assert msg.startswith("opened BUY 0.06 lots")
    req = t.mt5.sent[0]
    assert req["sl"] == pytest.approx(2650.3 - 15) and req["tp"] == pytest.approx(2650.3 + 25)
    assert req["magic"] == mg.MAGIC_BASE + 60 and req["type_filling"] == FakeMT5.ORDER_FILLING_IOC
    assert c.execute("SELECT tf, side, status FROM gold_trades").fetchone() == ("1h", "BUY", "open")


def test_real_money_account_is_refused():
    t = link(demo=False)
    with pytest.raises(mg.NotDemoError):
        t.open_trade(db(), buy(), 1, 100, 3)
    assert t.mt5.sent == []


def test_one_trade_per_timeframe_and_a_cap_overall():
    t, c = link(), db()
    t.open_trade(c, buy("1h"), 1, 100, 2)
    assert "already open" in t.open_trade(c, buy("1h"), 2, 100, 2)
    t.open_trade(c, buy("4h"), 3, 100, 2)
    assert "limit 2" in t.open_trade(c, buy("15m"), 4, 100, 2)
    assert len(t.mt5.sent) == 2


def test_sync_updates_live_profit_and_records_the_close():
    t, c = link(), db()
    t.open_trade(c, buy(), 1, 100, 3)
    ticket = t.mt5.positions[0].ticket
    t.mt5.positions[0].profit = 42.0
    assert t.sync(c) == [] and c.execute("SELECT profit FROM gold_trades").fetchone()[0] == 42.0
    t.mt5.close(ticket, 150.0, 2675.3)
    [(tk, tf, profit)] = t.sync(c)
    assert (tk, tf, profit) == (ticket, "1h", pytest.approx(143.0))
    status, closed_ts = c.execute("SELECT status, closed_ts FROM gold_trades").fetchone()
    assert status == "closed" and abs(closed_ts - time.time()) < 60
    assert mg.today_profit(c) == pytest.approx(143.0)


def test_settings_from_env():
    s = mg.trade_settings({"MT5_TIMEFRAMES": "5m, 1h, 2h", "MT5_RISK_USD": "50", "MT5_TRADE": "0"})
    assert s["timeframes"] == ("5m", "1h") and s["risk_usd"] == 50 and not s["trade"]


def test_gold_market_hours():
    assert mg.gold_session(datetime(2026, 12, 5, 12, tzinfo=timezone.utc))[0] is False          # Saturday
    assert mg.gold_session(datetime(2026, 12, 3, 13, tzinfo=timezone.utc)) == (True, "London and New York overlap: the busiest hours")
    assert mg.gold_session(datetime(2026, 12, 3, 21, 30, tzinfo=timezone.utc))[0] is False       # daily break


def test_desk_places_a_new_buy_on_mt5_and_snapshots_the_account(monkeypatch):
    t, c, sent = link(), g.connect(":memory:"), []

    class N:
        async def send(self, text):
            sent.append(text)

    desk = GoldDesk(c, t, N(), timeframes=("1h",), fetch_news=False,
                    trade={"trade": True, "timeframes": ("1h",), "risk_usd": 100, "max_open": 3, "min_score": 60})
    monkeypatch.setattr(g, "advise", lambda df, tf, source, *a, **k: g.Advice(
        (df.index[-1] + pd.Timedelta(hours=1)).timestamp(), tf, source, "BUY", 70, 2650, 2650, 2635, 2675, ["test"]))
    asyncio.run(desk.step())
    assert len(t.mt5.sent) == 1 and any("MT5 demo: opened BUY" in s for s in sent)
    assert c.execute("SELECT demo, balance, symbol FROM gold_account").fetchone() == (1, 10_000.0, "XAUUSD.m")


def test_market_read_words():
    up = pd.DataFrame({"open": np.arange(300.0), "close": np.arange(300.0) + 0.9, "high": np.arange(300.0) + 1,
                       "low": np.arange(300.0) - 0.1}, index=pd.date_range("2026-11-01", periods=300, freq="1h", tz="UTC"))
    r = g.market_read(up, 60)
    assert r["pressure_words"] == "buyers in control" and r["momentum"].startswith("overbought")
    assert r["support"] < r["price"] <= r["resistance"] and r["day_range"] > 0


def test_page_shows_the_metatrader_account(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    path = str(tmp_path / "gold.db")
    t, c = link(), g.connect(path)
    desk = GoldDesk(c, t, None, timeframes=("1h",), fetch_news=False,
                    trade={"trade": True, "timeframes": ("1h",), "risk_usd": 100, "max_open": 3, "min_score": 60})
    asyncio.run(desk.step())
    t.open_trade(c, buy("4h"), 1, 100, 3)
    t.mt5.close(t.mt5.positions[0].ticket, -150.0, 2635.3)
    t.sync(c)
    t.open_trade(c, buy(), 2, 100, 3)
    c.commit()
    c.close()
    monkeypatch.setenv("GOLD_DB_PATH", path)
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "pages" / "2_Gold_desk.py"), default_timeout=60).run()
    assert not at.exception
    assert [m.label for m in at.metric] == ["Balance", "Equity", "Closed today", "Closed trades"]
    assert at.metric[3].value == "1"
    assert any("Market now" in m.value for m in at.markdown)


# -- controls from the page ----------------------------------------------------------------------------------------
BASE = {"trade": True, "timeframes": ("1h",), "risk_usd": 100, "max_open": 3, "min_score": 60, "cooldown_min": 0,
        "daily_loss_usd": 300}


def test_page_settings_override_env_within_safe_limits():
    c = db()
    mg.save_settings(c, risk_usd=50, timeframes=("5m", "15m"), trade=False, max_open=99, min_score=10)
    s = mg.load_settings(c, BASE)
    assert s["risk_usd"] == 50 and s["timeframes"] == ("5m", "15m") and s["trade"] is False
    assert s["max_open"] == 5 and s["min_score"] == g.MIN_SCORE           # clamped
    with pytest.raises(KeyError):
        mg.save_settings(c, real_account=True)


def desk_with(t, c, **over):
    return GoldDesk(c, t, None, timeframes=("1h",), fetch_news=False, trade={**BASE, **over})


def fake_buy(monkeypatch, score=70):
    monkeypatch.setattr(g, "advise", lambda df, tf, source, *a, **k: g.Advice(
        (df.index[-1] + pd.Timedelta(hours=1)).timestamp(), tf, source, "BUY", score, 2650, 2650, 2635, 2675, ["t"]))


def test_stop_button_means_no_new_trades(monkeypatch):
    t, c = link(), g.connect(":memory:")
    desk = desk_with(t, c)
    mg.save_settings(c, trade=False)
    fake_buy(monkeypatch)
    asyncio.run(desk.step())
    assert t.mt5.sent == [] and c.execute("SELECT trading, note FROM gold_account").fetchone() == (0, "stopped from the page")


def test_cooldown_between_trades(monkeypatch):
    t, c = link(), g.connect(":memory:")
    desk = desk_with(t, c, timeframes=("1h", "4h"), cooldown_min=30)
    desk.timeframes = ("1h", "4h")
    fake_buy(monkeypatch)
    asyncio.run(desk.step())
    assert len(t.mt5.sent) == 1                                            # the 4h buy waits for the cooldown


def test_real_account_blocks_trading_for_good(monkeypatch):
    t, c = link(demo=False), g.connect(":memory:")
    desk = desk_with(t, c)
    fake_buy(monkeypatch)
    alerts = asyncio.run(desk.step())
    assert t.mt5.sent == [] and any("REAL-money" in a for a in alerts) and desk.blocked
    assert c.execute("SELECT trading FROM gold_account").fetchone()[0] == 0


def test_close_all_request_from_the_page():
    t, c = link(), g.connect(":memory:")
    desk = desk_with(t, c)
    t.open_trade(c, buy("1h"), 1, 100, 3)
    t.open_trade(c, buy("4h"), 2, 100, 3)
    mg.request(c, "close_all")
    alerts = asyncio.run(desk.step())
    assert t.mt5.positions == [] and any("closed 2 of 2" in a for a in alerts)
    assert [r for r in t.mt5.sent if "position" in r][0]["type"] == FakeMT5.ORDER_TYPE_SELL
    assert not mg.take_request(c, "close_all")                             # done once


def test_page_start_stop_and_settings(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    path = str(tmp_path / "gold.db")
    t, c = link(), g.connect(path)
    asyncio.run(desk_with(t, c).step())
    c.commit()
    c.close()
    monkeypatch.setenv("GOLD_DB_PATH", path)
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    monkeypatch.delenv("MT5_TRADE", raising=False)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "pages" / "2_Gold_desk.py"), default_timeout=60).run()
    assert not at.exception
    at.button(key="startstop").click().run()
    c = g.connect(path)
    assert mg.load_settings(c, BASE)["trade"] is False
    c.close()
    at.number_input[0].set_value(40.0)
    at.button[[b.label for b in at.button].index("Save settings")].click().run()
    assert not at.exception
    c = g.connect(path)
    assert mg.load_settings(c, BASE)["risk_usd"] == 40.0


def test_daily_loss_limit_stops_new_trades_for_the_day(monkeypatch):
    t, c = link(), g.connect(":memory:")
    desk = desk_with(t, c, timeframes=("1h", "4h"), daily_loss_usd=150)
    desk.timeframes = ("1h", "4h")
    mg.ensure_schema(c)
    c.execute("INSERT INTO gold_trades (ticket, tf, side, status, profit, closed_ts) VALUES (1, '1h', 'BUY', 'closed', -120, ?)",
              (time.time(),))
    c.execute("INSERT INTO gold_trades (ticket, tf, side, status, profit, opened_ts) VALUES (2, '4h', 'BUY', 'open', -40, ?)",
              (time.time() - 7200,))
    fake_buy(monkeypatch)
    alerts = asyncio.run(desk.step())
    assert t.mt5.sent == [] and sum("today's demo loss reached $150" in a for a in alerts) == 1
