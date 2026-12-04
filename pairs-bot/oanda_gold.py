"""Gold desk demo trading on an OANDA practice account: works on Linux, no MetaTrader needed.

Set in .env:
    GOLD_SOURCE=oanda-demo
    OANDA_TOKEN=...            # from your free OANDA practice (demo) account: My Services > Manage API Access
    OANDA_ACCOUNT_ID=...       # optional: the practice account to use (default: the first one)

Then gold_watch.py reads XAU/USD from OANDA and places each BUY or SELL on the practice account with its stop and
target, sized to risk about MT5_RISK_USD ($100). The same page controls work (Start/Stop, risk, trades at once,
cooldown, timeframes, lowest score, daily loss limit, close all); they keep their MT5_ names in .env.

Demo only: it only ever talks to OANDA's practice server, api-fxpractice.oanda.com, which has no real money.
With OANDA_ENV=live it refuses to trade. Not financial advice.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

import gold as g
from mt5_gold import NotDemoError

PRACTICE = "https://api-fxpractice.oanda.com"
INSTRUMENT = "XAU_USD"
TAG = "golddesk"                       # our trades carry tag golddesk-<tf>, so we only touch our own


class OandaTrader(g.OandaGold):
    """XAU/USD prices and demo trades on an OANDA practice account. Same methods gold_watch.py uses for MT5."""

    name = "oanda"

    def __init__(self, token: str, account_id: str = "", env: str = "practice") -> None:
        super().__init__(token, env)
        self.account_id = account_id
        self._spec: dict | None = None

    # -- plumbing --------------------------------------------------------------------------------
    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method, headers={
            "Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            try:
                return {"_error": exc.code, **json.loads(payload or b"{}")}
            except ValueError:
                return {"_error": exc.code, "errorMessage": payload.decode("utf-8", "replace")[:200]}

    def is_demo(self) -> bool:
        return self.base == PRACTICE

    def account(self) -> str:
        if not self.account_id:
            accounts = self._call("GET", "/v3/accounts").get("accounts") or []
            if not accounts:
                raise RuntimeError("no OANDA practice account found for this token")
            self.account_id = accounts[0]["id"]
        return self.account_id

    def spec(self) -> dict:
        if self._spec is None:
            got = self._call("GET", f"/v3/accounts/{self.account()}/instruments?instruments={INSTRUMENT}")
            ins = (got.get("instruments") or [{}])[0]
            self._spec = {"digits": int(ins.get("displayPrecision", 3)),
                          "unit_digits": int(ins.get("tradeUnitsPrecision", 0)),
                          "min_units": float(ins.get("minimumTradeSize", 1))}
        return self._spec

    def quote(self) -> tuple[float | None, float | None]:
        got = self._call("GET", f"/v3/accounts/{self.account()}/pricing?instruments={INSTRUMENT}")
        p = (got.get("prices") or [{}])[0]
        if not p.get("tradeable", True) or not p.get("bids") or not p.get("asks"):
            return None, None
        return float(p["bids"][0]["price"]), float(p["asks"][0]["price"])

    def ours(self) -> list[dict]:
        trades = self._call("GET", f"/v3/accounts/{self.account()}/openTrades").get("trades") or []
        return [t for t in trades if t.get("instrument") == INSTRUMENT
                and str((t.get("clientExtensions") or {}).get("tag", "")).startswith(TAG)]

    # -- what gold_watch.py calls ----------------------------------------------------------------
    def snapshot(self, conn: sqlite3.Connection, trading: bool, note: str = "") -> dict:
        a = self._call("GET", f"/v3/accounts/{self.account()}/summary").get("account")
        if not a:
            return {}
        bid, ask = self.quote()
        rate = float(a.get("marginRate") or 0)
        snap = dict(ts=time.time(), login=a.get("id"), server="OANDA practice" if self.is_demo() else "OANDA live",
                    company="OANDA", currency=a.get("currency"), balance=float(a.get("balance", 0)),
                    equity=float(a.get("NAV", 0)), profit=float(a.get("unrealizedPL", 0)),
                    margin_free=float(a.get("marginAvailable", 0)), leverage=int(round(1 / rate)) if rate else None,
                    symbol=INSTRUMENT, bid=bid, ask=ask, spread=(ask - bid) if bid and ask else None,
                    demo=int(self.is_demo()), trading=int(trading), note=note)
        cols = list(snap)
        conn.execute(f"INSERT OR REPLACE INTO gold_account (id, {','.join(cols)}) VALUES (1, {','.join('?' * len(cols))})",
                     tuple(snap.values()))
        return snap

    def open_trade(self, conn: sqlite3.Connection, advice: g.Advice, advice_id: int, risk_usd: float,
                   max_open: int) -> str:
        """Places the advice on the practice account with its stop and target. Returns what happened, in words."""
        if not self.is_demo():
            raise NotDemoError("OANDA_ENV is not 'practice'. The gold desk only trades OANDA practice (demo) accounts.")
        ours = self.ours()
        if any((t.get("clientExtensions") or {}).get("tag") == f"{TAG}-{advice.tf}" for t in ours):
            return f"skipped: a {advice.tf} trade is already open"
        if len(ours) >= max_open:
            return f"skipped: {len(ours)} trades already open (limit {max_open})"
        bid, ask = self.quote()
        if not bid or not ask:
            return "skipped: no live gold price from OANDA (market closed?)"
        buy = advice.action == "BUY"
        side, price = (1, ask) if buy else (-1, bid)
        spec = self.spec()
        stop_dist, target_dist = abs(advice.entry - advice.stop), abs(advice.target - advice.entry)
        if stop_dist <= 0:
            return "skipped: the advice has no stop distance"
        step = 10 ** -spec["unit_digits"]
        units = math.floor(risk_usd / stop_dist / step) * step                # 1 unit = 1 ounce: $1 a $1 move
        if units < spec["min_units"]:
            units = spec["min_units"]
            if units * stop_dist > 2 * risk_usd:
                return f"skipped: the smallest trade would risk more than twice ${risk_usd:,.0f}"
        d = spec["digits"]
        sl, tp = round(price - side * stop_dist, d), round(price + side * target_dist, d)
        units_txt = f"{side * units:.{spec['unit_digits']}f}"
        ext = {"tag": f"{TAG}-{advice.tf}", "comment": f"gold desk {advice.tf} {advice.score}"}
        res = self._call("POST", f"/v3/accounts/{self.account()}/orders", {"order": {
            "type": "MARKET", "instrument": INSTRUMENT, "units": units_txt, "timeInForce": "FOK",
            "positionFill": "DEFAULT", "stopLossOnFill": {"price": f"{sl:.{d}f}"},
            "takeProfitOnFill": {"price": f"{tp:.{d}f}"}, "tradeClientExtensions": ext}})
        fill = res.get("orderFillTransaction") or {}
        opened = fill.get("tradeOpened")
        if not opened:
            why = ((res.get("orderCancelTransaction") or {}).get("reason") or res.get("errorMessage")
                   or res.get("_error") or "no reason given")
            return f"order refused by OANDA: {why}"
        ticket, fill_price = int(opened["tradeID"]), float(opened.get("price") or fill.get("price") or price)
        conn.execute("INSERT OR REPLACE INTO gold_trades (ticket, advice_id, tf, side, volume, open_price, sl, tp, "
                     "opened_ts, score, status, profit, note) VALUES (?,?,?,?,?,?,?,?,?,?,'open',0,?)",
                     (ticket, advice_id, advice.tf, advice.action, units, fill_price, sl, tp, time.time(),
                      advice.score, ext["comment"]))
        return f"opened {advice.action} {units:g} oz at {fill_price:,.2f}, stop {sl:,.2f}, target {tp:,.2f} (demo)"

    def close_all(self, conn: sqlite3.Connection) -> str:
        if not self.is_demo():
            raise NotDemoError("OANDA_ENV is not 'practice'. The gold desk only touches OANDA practice accounts.")
        ours = self.ours()
        done = sum("orderFillTransaction" in self._call("PUT", f"/v3/accounts/{self.account()}/trades/{t['id']}/close")
                   for t in ours)
        return f"closed {done} of {len(ours)} demo trades" if ours else "no demo trades were open"

    def sync(self, conn: sqlite3.Connection) -> list[tuple[int, str, float]]:
        """Updates open trades' live profit and records those OANDA has closed. Returns (ticket, tf, profit) closed."""
        closed = []
        for ticket, tf in conn.execute("SELECT ticket, tf FROM gold_trades WHERE status='open'").fetchall():
            t = self._call("GET", f"/v3/accounts/{self.account()}/trades/{ticket}").get("trade")
            if not t:
                continue
            if t.get("state") == "OPEN":
                conn.execute("UPDATE gold_trades SET profit=? WHERE ticket=?", (float(t.get("unrealizedPL", 0)), ticket))
                continue
            profit = float(t.get("realizedPL", 0)) + float(t.get("financing", 0))
            when = pd.Timestamp(t["closeTime"]).timestamp() if t.get("closeTime") else time.time()
            conn.execute("UPDATE gold_trades SET status='closed', profit=?, close_price=?, closed_ts=? WHERE ticket=?",
                         (round(profit, 2), float(t.get("averageClosePrice") or 0) or None, when, ticket))
            closed.append((ticket, tf, profit))
        return closed


def from_env(env: dict | None = None) -> OandaTrader:
    env = env if env is not None else os.environ
    if not env.get("OANDA_TOKEN"):
        raise RuntimeError("GOLD_SOURCE=oanda-demo needs OANDA_TOKEN in .env (free OANDA practice account)")
    return OandaTrader(env["OANDA_TOKEN"], env.get("OANDA_ACCOUNT_ID", ""), env.get("OANDA_ENV", "practice"))
