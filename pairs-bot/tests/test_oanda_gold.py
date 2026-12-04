"""OANDA practice trading for the gold desk (Linux): orders, sizing, demo-only guard, sync, close-all, the desk."""

from __future__ import annotations

import asyncio
import time

import pandas as pd
import pytest

import gold as g
import mt5_gold
import oanda_gold
from gold_watch import GoldDesk


class FakeOanda(oanda_gold.OandaTrader):
    """Answers the few OANDA v3 calls the trader makes, and remembers what was sent."""

    def __init__(self, env="practice"):
        super().__init__("token", "101-001-1-001", env)
        self.sent, self.open, self.closed, self.next_id = [], {}, {}, 500

    def candles(self, tf, count=g.BARS):
        return g.SimGold(end=pd.Timestamp("2026-12-03 08:00", tz="UTC")).candles(tf, count)

    def _call(self, method, path, body=None):
        self.sent.append((method, path, body))
        acct = f"/v3/accounts/{self.account_id}"
        if path.startswith(acct + "/instruments"):
            return {"instruments": [{"displayPrecision": 3, "tradeUnitsPrecision": 0, "minimumTradeSize": "1"}]}
        if path.startswith(acct + "/pricing"):
            return {"prices": [{"tradeable": True, "bids": [{"price": "2649.500"}], "asks": [{"price": "2650.000"}]}]}
        if path == acct + "/openTrades":
            return {"trades": list(self.open.values())}
        if path == acct + "/summary":
            return {"account": {"id": self.account_id, "currency": "USD", "balance": "100000.0", "NAV": "100012.5",
                                "unrealizedPL": "12.5", "marginAvailable": "95000", "marginRate": "0.05"}}
        if method == "POST" and path == acct + "/orders":
            self.next_id += 1
            tid = str(self.next_id)
            self.open[tid] = {"id": tid, "instrument": "XAU_USD", "unrealizedPL": "0",
                              "clientExtensions": body["order"]["tradeClientExtensions"]}
            return {"orderFillTransaction": {"tradeOpened": {"tradeID": tid, "price": "2650.000"}}}
        if method == "PUT" and path.endswith("/close"):
            tid = path.split("/")[-2]
            self.closed[tid] = self.open.pop(tid)
            return {"orderFillTransaction": {"id": "x"}}
        if path.startswith(acct + "/trades/"):
            tid = path.split("/")[-1]
            if tid in self.open:
                return {"trade": {"state": "OPEN", "unrealizedPL": "-20.5"}}
            return {"trade": {"state": "CLOSED", "realizedPL": "166.0", "financing": "-1.0",
                              "averageClosePrice": "2675.000", "closeTime": "2026-12-03T09:00:00.000000000Z"}}
        return {}


def advice(tf="1h", action="BUY", score=70):
    return g.Advice(time.time(), tf, "oanda", action, score, 2650.0, 2650.0, 2635.0, 2675.0, ["test"])


def conn():
    c = g.connect(":memory:")
    mt5_gold.ensure_schema(c)
    return c


def test_buy_risks_about_the_set_dollars_with_stop_and_target():
    t, c = FakeOanda(), conn()
    what = t.open_trade(c, advice(), 1, 100.0, 3)
    order = next(b for m, p, b in t.sent if m == "POST")["order"]
    assert order["units"] == "6"                                   # $100 / $15 stop = 6 ounces
    assert order["stopLossOnFill"]["price"] == "2635.000" and order["takeProfitOnFill"]["price"] == "2675.000"
    assert order["tradeClientExtensions"]["tag"] == "golddesk-1h"
    assert what.startswith("opened BUY 6 oz") and "(demo)" in what
    assert c.execute("SELECT tf, side, volume, status FROM gold_trades").fetchone() == ("1h", "BUY", 6.0, "open")


def test_sell_goes_negative_units_with_stop_above():
    t, c = FakeOanda(), conn()
    a = g.Advice(time.time(), "4h", "oanda", "SELL", 72, 2650.0, 2650.0, 2665.0, 2625.0, [])
    t.open_trade(c, a, 1, 100.0, 3)
    order = next(b for m, p, b in t.sent if m == "POST")["order"]
    assert order["units"] == "-6"
    assert float(order["stopLossOnFill"]["price"]) == pytest.approx(2664.5)    # from the bid, $15 above


def test_only_practice_accounts_ever_trade():
    t = FakeOanda(env="live")
    assert not t.is_demo()
    with pytest.raises(mt5_gold.NotDemoError):
        t.open_trade(conn(), advice(), 1, 100.0, 3)
    with pytest.raises(mt5_gold.NotDemoError):
        t.close_all(conn())
    assert not any(m in ("POST", "PUT") for m, _, _ in t.sent)


def test_one_trade_per_timeframe_and_a_cap_overall():
    t, c = FakeOanda(), conn()
    t.open_trade(c, advice("1h"), 1, 100.0, 2)
    assert t.open_trade(c, advice("1h"), 2, 100.0, 2) == "skipped: a 1h trade is already open"
    t.open_trade(c, advice("4h"), 3, 100.0, 2)
    assert t.open_trade(c, advice("15m"), 4, 100.0, 2).startswith("skipped: 2 trades already open")


def test_sync_records_the_close_and_close_all_only_touches_ours():
    t, c = FakeOanda(), conn()
    t.open_trade(c, advice("1h"), 1, 100.0, 3)
    t.open_trade(c, advice("4h"), 2, 100.0, 3)
    t.open["999"] = {"id": "999", "instrument": "XAU_USD", "clientExtensions": {"tag": "my-own-trade"}}
    assert t.sync(c) == []
    assert c.execute("SELECT profit FROM gold_trades WHERE tf='1h'").fetchone()[0] == -20.5
    assert t.close_all(c) == "closed 2 of 2 demo trades" and "999" in t.open
    closed = t.sync(c)
    assert sorted(tf for _, tf, _ in closed) == ["1h", "4h"] and closed[0][2] == pytest.approx(165.0)
    row = c.execute("SELECT status, close_price, closed_ts FROM gold_trades WHERE tf='1h'").fetchone()
    assert row == ("closed", 2675.0, pd.Timestamp("2026-12-03T09:00:00Z").timestamp())


def test_snapshot_marks_the_practice_account_as_demo():
    t, c = FakeOanda(), conn()
    snap = t.snapshot(c, True, "trading 1h")
    assert snap["demo"] == 1 and snap["server"] == "OANDA practice" and snap["leverage"] == 20
    assert c.execute("SELECT balance, spread FROM gold_account").fetchone() == (100000.0, pytest.approx(0.5))


def test_source_from_env_picks_oanda_demo_trading():
    src = g.source_from_env({"GOLD_SOURCE": "oanda-demo", "OANDA_TOKEN": "x", "OANDA_ACCOUNT_ID": "101-1"})
    assert isinstance(src, oanda_gold.OandaTrader) and src.is_demo() and src.name == "oanda"
    with pytest.raises(RuntimeError):
        g.source_from_env({"GOLD_SOURCE": "oanda-demo"})


def test_desk_places_a_new_buy_on_oanda(monkeypatch):
    t, c, sent = FakeOanda(), g.connect(":memory:"), []

    class N:
        async def send(self, text):
            sent.append(text)

    desk = GoldDesk(c, t, N(), timeframes=("1h",), fetch_news=False,
                    trade={"trade": True, "timeframes": ("1h",), "risk_usd": 100, "max_open": 3, "min_score": 60})
    monkeypatch.setattr(g, "advise", lambda df, tf, source, *a, **k: g.Advice(
        (df.index[-1] + pd.Timedelta(hours=1)).timestamp(), tf, source, "BUY", 70, 2650, 2650, 2635, 2675, ["test"]))
    asyncio.run(desk.step())
    assert any("OANDA demo: opened BUY" in s for s in sent)
    assert c.execute("SELECT demo, company FROM gold_account").fetchone() == (1, "OANDA")
