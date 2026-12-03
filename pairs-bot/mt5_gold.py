"""MetaTrader 5 for the gold desk: gold prices from your broker's MT5 terminal, and demo trades from the desk's advice.

Set up once (Windows, where MetaTrader 5 runs):
  1. Install MetaTrader 5 from your broker (or metatrader5.com), open it and log in to a DEMO account
     (File > Open an Account > pick a server > Demo). Tick Tools > Options > Expert Advisors > "Allow algorithmic trading".
  2. pip install MetaTrader5   (already in requirements.txt on Windows)
  3. In .env:  GOLD_SOURCE=mt5   and optionally MT5_SYMBOL=XAUUSD, MT5_TIMEFRAMES=5m,15m,1h,4h, MT5_RISK_USD=100

Safety: every order checks the account is a DEMO account first and refuses otherwise; there is no switch to turn
that off. Every order carries a stop and a target. One trade per timeframe at a time, at most MT5_MAX_OPEN overall.
Not financial advice.
"""

from __future__ import annotations

import logging
import math
import os
import sqlite3
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import gold as g

log = logging.getLogger("gold.mt5")

MT5_TIMEFRAME = {"5m": "TIMEFRAME_M5", "15m": "TIMEFRAME_M15", "1h": "TIMEFRAME_H1", "4h": "TIMEFRAME_H4",
                 "1D": "TIMEFRAME_D1"}
MAGIC_BASE = 2_026_000                       # our orders carry MAGIC_BASE + timeframe minutes, so we only touch our own
SYMBOL_GUESSES = ("XAUUSD", "XAUUSD.", "XAUUSDm", "XAUUSD.m", "XAUUSD.a", "GOLD", "XAUUSD+", "XAUUSD.pro")

SCHEMA = """
CREATE TABLE IF NOT EXISTS gold_trades (
    ticket INTEGER PRIMARY KEY, advice_id INTEGER, tf TEXT, side TEXT, volume REAL, open_price REAL, sl REAL,
    tp REAL, opened_ts REAL, score INTEGER, status TEXT DEFAULT 'open',   -- open / closed
    profit REAL DEFAULT 0, close_price REAL, closed_ts REAL, note TEXT
);
CREATE TABLE IF NOT EXISTS gold_settings (key TEXT PRIMARY KEY, value TEXT);   -- set from the Gold desk page
CREATE TABLE IF NOT EXISTS gold_account (
    id INTEGER PRIMARY KEY CHECK (id = 1), ts REAL, login INTEGER, server TEXT, company TEXT, currency TEXT,
    balance REAL, equity REAL, profit REAL, margin_free REAL, leverage INTEGER, symbol TEXT, bid REAL, ask REAL,
    spread REAL, demo INTEGER, trading INTEGER, note TEXT
);
"""


class NotDemoError(RuntimeError):
    """Raised when the MT5 terminal is logged in to a real-money account."""


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def lot_size(risk_usd: float, loss_per_lot: float, vmin: float, vmax: float, step: float) -> float:
    """Lots so that hitting the stop loses about ``risk_usd``; 0 when even the smallest lot would lose over twice that."""
    if loss_per_lot <= 0 or step <= 0:
        return 0.0
    raw = risk_usd / loss_per_lot
    lots = math.floor(raw / step + 1e-9) * step
    if lots < vmin:
        return vmin if vmin * loss_per_lot <= 2 * risk_usd else 0.0
    return round(min(lots, vmax), 8)


class MT5Gold:
    """Gold candles from the MetaTrader 5 terminal on this computer, plus the demo trader. ``name`` is 'mt5'."""

    name = "mt5"

    def __init__(self, symbol: str = "", login: str = "", password: str = "", server: str = "", path: str = "",
                 mt5=None) -> None:
        if mt5 is None:
            import MetaTrader5 as mt5                      # Windows only; pip install MetaTrader5
        self.mt5 = mt5
        kwargs = {}
        if login:
            kwargs.update(login=int(login), password=password, server=server)
        ok = mt5.initialize(path, **kwargs) if path else mt5.initialize(**kwargs)
        if not ok:
            raise RuntimeError(f"MetaTrader 5 didn't start: {mt5.last_error()}. Is the terminal installed and logged in?")
        self.symbol = self._find_symbol(symbol)
        self._offset: float | None = None

    # -- connection and symbol --------------------------------------------------------------------
    def _find_symbol(self, wanted: str) -> str:
        m = self.mt5
        for name in ([wanted] if wanted else []) + list(SYMBOL_GUESSES):
            if name and m.symbol_info(name) is not None and m.symbol_select(name, True):
                return name
        found = [s.name for s in (m.symbols_get("*XAU*") or ()) if "USD" in s.name.upper()]
        if found and m.symbol_select(found[0], True):
            return found[0]
        raise RuntimeError("No gold symbol (XAUUSD) on this MT5 account. Set MT5_SYMBOL to the name in Market Watch.")

    def is_demo(self) -> bool:
        acct = self.mt5.account_info()
        return acct is not None and acct.trade_mode == self.mt5.ACCOUNT_TRADE_MODE_DEMO

    def server_offset(self) -> float:
        """Seconds the broker's server clock runs ahead of UTC (MT5 candle times are in server time)."""
        tick = self.mt5.symbol_info_tick(self.symbol)
        if tick is None or not tick.time:
            return self._offset or 0.0
        off = round((tick.time - time.time()) / 1800) * 1800
        if abs(off) <= 14 * 3600:
            self._offset = float(off)
        return self._offset or 0.0

    # -- prices -----------------------------------------------------------------------------------
    def candles(self, tf: str, count: int = g.BARS) -> pd.DataFrame:
        m = self.mt5
        rates = m.copy_rates_from_pos(self.symbol, getattr(m, MT5_TIMEFRAME[tf]), 1, count)   # 1 = skip the forming one
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"no {tf} gold candles from MT5: {m.last_error()}")
        r = np.asarray(rates)
        offset = self.server_offset()
        idx = pd.to_datetime(r["time"].astype("int64") - int(offset), unit="s", utc=True)
        df = pd.DataFrame({"open": r["open"], "high": r["high"], "low": r["low"], "close": r["close"],
                           "volume": r["tick_volume"].astype(float)}, index=idx)
        df.index.name = "time"
        return df.sort_index()

    # -- account ----------------------------------------------------------------------------------
    def snapshot(self, conn: sqlite3.Connection, trading: bool, note: str = "") -> dict:
        m = self.mt5
        acct, tick, info = m.account_info(), m.symbol_info_tick(self.symbol), m.symbol_info(self.symbol)
        if acct is None:
            return {}
        snap = dict(ts=time.time(), login=acct.login, server=acct.server, company=getattr(acct, "company", ""),
                    currency=acct.currency, balance=acct.balance, equity=acct.equity, profit=acct.profit,
                    margin_free=acct.margin_free, leverage=acct.leverage, symbol=self.symbol,
                    bid=getattr(tick, "bid", None), ask=getattr(tick, "ask", None),
                    spread=(tick.ask - tick.bid) if tick else None,
                    demo=int(acct.trade_mode == m.ACCOUNT_TRADE_MODE_DEMO), trading=int(trading), note=note)
        cols = list(snap)
        conn.execute(f"INSERT OR REPLACE INTO gold_account (id, {','.join(cols)}) VALUES (1, {','.join('?' * len(cols))})",
                     tuple(snap.values()))
        return snap

    # -- trading ----------------------------------------------------------------------------------
    def _filling(self, info) -> int:
        m, mode = self.mt5, int(getattr(info, "filling_mode", 0) or 0)
        if mode & 1:
            return m.ORDER_FILLING_FOK
        if mode & 2:
            return m.ORDER_FILLING_IOC
        return m.ORDER_FILLING_RETURN

    def open_trade(self, conn: sqlite3.Connection, advice: g.Advice, advice_id: int, risk_usd: float,
                   max_open: int) -> str:
        """Places the advice on the DEMO account with its stop and target. Returns what happened, in words."""
        m = self.mt5
        if not self.is_demo():
            raise NotDemoError("MetaTrader is logged in to a REAL-money account. The gold desk only trades demo accounts.")
        magic = MAGIC_BASE + g.TIMEFRAMES[advice.tf]
        ours = [p for p in (m.positions_get(symbol=self.symbol) or ()) if MAGIC_BASE <= p.magic < MAGIC_BASE + 10_000]
        if any(p.magic == magic for p in ours):
            return f"skipped: a {advice.tf} trade is already open"
        if len(ours) >= max_open:
            return f"skipped: {len(ours)} trades already open (limit {max_open})"
        info, tick = m.symbol_info(self.symbol), m.symbol_info_tick(self.symbol)
        if info is None or tick is None or not tick.ask:
            return "skipped: no live gold price in MT5 (market closed?)"
        buy = advice.action == "BUY"
        price = tick.ask if buy else tick.bid
        side = 1 if buy else -1
        stop_dist, target_dist = abs(advice.entry - advice.stop), abs(advice.target - advice.entry)
        digits = int(getattr(info, "digits", 2))
        sl, tp = round(price - side * stop_dist, digits), round(price + side * target_dist, digits)
        min_dist = float(getattr(info, "trade_stops_level", 0) or 0) * float(getattr(info, "point", 0.01) or 0.01)
        if stop_dist < min_dist or target_dist < min_dist:
            return f"skipped: stop {stop_dist:.2f} is closer than the broker allows ({min_dist:.2f})"
        order_type = m.ORDER_TYPE_BUY if buy else m.ORDER_TYPE_SELL
        loss = m.order_calc_profit(order_type, self.symbol, 1.0, price, sl)
        lots = lot_size(risk_usd, abs(loss or 0.0), info.volume_min, info.volume_max, info.volume_step)
        if lots <= 0:
            return f"skipped: the smallest lot would risk more than twice ${risk_usd:,.0f}"
        request = {"action": m.TRADE_ACTION_DEAL, "symbol": self.symbol, "volume": lots, "type": order_type,
                   "price": price, "sl": sl, "tp": tp, "deviation": 30, "magic": magic,
                   "comment": f"gold desk {advice.tf} {advice.score}", "type_time": m.ORDER_TIME_GTC,
                   "type_filling": self._filling(info)}
        res = m.order_send(request)
        if res is None or res.retcode not in (m.TRADE_RETCODE_DONE, m.TRADE_RETCODE_PLACED):
            why = getattr(res, "comment", None) or m.last_error()
            return f"order refused by MT5: {why}"
        ticket = int(getattr(res, "order", 0) or getattr(res, "deal", 0))
        fill = float(getattr(res, "price", 0) or price)
        conn.execute("INSERT OR REPLACE INTO gold_trades (ticket, advice_id, tf, side, volume, open_price, sl, tp, "
                     "opened_ts, score, status, profit, note) VALUES (?,?,?,?,?,?,?,?,?,?,'open',0,?)",
                     (ticket, advice_id, advice.tf, advice.action, lots, fill, sl, tp, time.time(), advice.score,
                      request["comment"]))
        return f"opened {advice.action} {lots:g} lots at {fill:,.2f}, stop {sl:,.2f}, target {tp:,.2f} (demo)"

    def close_all(self, conn: sqlite3.Connection) -> str:
        """Closes every open gold desk trade at market (demo account only). Returns what happened, in words."""
        m = self.mt5
        if not self.is_demo():
            raise NotDemoError("MetaTrader is logged in to a REAL-money account. The gold desk only touches demo accounts.")
        ours = [p for p in (m.positions_get(symbol=self.symbol) or ()) if MAGIC_BASE <= p.magic < MAGIC_BASE + 10_000]
        tick, info = m.symbol_info_tick(self.symbol), m.symbol_info(self.symbol)
        done = 0
        for p in ours:
            sell = p.type == m.ORDER_TYPE_BUY
            res = m.order_send({"action": m.TRADE_ACTION_DEAL, "symbol": self.symbol, "volume": p.volume,
                                "type": m.ORDER_TYPE_SELL if sell else m.ORDER_TYPE_BUY, "position": p.ticket,
                                "price": tick.bid if sell else tick.ask, "deviation": 30, "magic": p.magic,
                                "comment": "gold desk close all", "type_time": m.ORDER_TIME_GTC,
                                "type_filling": self._filling(info)})
            done += res is not None and res.retcode in (m.TRADE_RETCODE_DONE, m.TRADE_RETCODE_PLACED)
        return f"closed {done} of {len(ours)} demo trades" if ours else "no demo trades were open"

    def sync(self, conn: sqlite3.Connection) -> list[tuple[int, str, float]]:
        """Updates open demo trades' live profit and closes those MT5 has closed. Returns (ticket, tf, profit) closed."""
        m, closed = self.mt5, []
        for ticket, tf in conn.execute("SELECT ticket, tf FROM gold_trades WHERE status='open'").fetchall():
            pos = m.positions_get(ticket=ticket)
            if pos:
                conn.execute("UPDATE gold_trades SET profit=?, sl=?, tp=? WHERE ticket=?",
                             (float(pos[0].profit), pos[0].sl, pos[0].tp, ticket))
                continue
            deals = m.history_deals_get(position=ticket) or ()
            outs = [d for d in deals if d.entry in (m.DEAL_ENTRY_OUT, m.DEAL_ENTRY_OUT_BY)]
            if not outs:
                continue                                   # history not loaded yet; try next pass
            profit = float(sum(d.profit + d.commission + d.swap + getattr(d, "fee", 0.0) for d in deals))
            last = max(outs, key=lambda d: d.time)
            conn.execute("UPDATE gold_trades SET status='closed', profit=?, close_price=?, closed_ts=? WHERE ticket=?",
                         (round(profit, 2), last.price, float(last.time) - self.server_offset(), ticket))
            closed.append((ticket, tf, profit))
        return closed


def trade_settings(env: dict | None = None) -> dict:
    env = env if env is not None else os.environ
    tfs = [t.strip() for t in env.get("MT5_TIMEFRAMES", "5m,15m,1h,4h").split(",") if t.strip() in g.TIMEFRAMES]
    return {"trade": env.get("MT5_TRADE", "1") not in ("0", "false", "no", ""),
            "timeframes": tuple(tfs),
            "risk_usd": float(env.get("MT5_RISK_USD", g.RISK_USD)),
            "max_open": int(env.get("MT5_MAX_OPEN", "3")),
            "min_score": int(env.get("MT5_MIN_SCORE", g.MIN_SCORE)),
            "cooldown_min": int(env.get("MT5_COOLDOWN_MIN", "0")),
            "daily_loss_usd": float(env.get("MT5_DAILY_LOSS_USD", 3 * g.RISK_USD))}


SETTING_TYPES = {"trade": lambda v: v in ("1", "true", "True"), "timeframes": lambda v: tuple(
    t for t in v.split(",") if t in g.TIMEFRAMES), "risk_usd": float, "max_open": int, "min_score": int,
    "cooldown_min": int, "daily_loss_usd": float}
LIMITS = {"risk_usd": (1.0, 1_000.0), "max_open": (1, 5), "min_score": (g.MIN_SCORE, 100), "cooldown_min": (0, 1_440),
          "daily_loss_usd": (1.0, 5_000.0)}


def load_settings(conn: sqlite3.Connection, base: dict) -> dict:
    """``base`` (from .env) with whatever was changed on the Gold desk page on top, kept inside safe limits."""
    out = dict(base)
    for key, value in conn.execute("SELECT key, value FROM gold_settings"):
        if key in SETTING_TYPES:
            try:
                out[key] = SETTING_TYPES[key](value)
            except ValueError:
                continue
    for key, (lo, hi) in LIMITS.items():
        if key in out:
            out[key] = type(lo)(min(max(out[key], lo), hi))
    return out


def save_settings(conn: sqlite3.Connection, **values) -> None:
    for key, value in values.items():
        if key not in SETTING_TYPES:
            raise KeyError(key)
        text = ",".join(value) if key == "timeframes" else ("1" if value is True else "0" if value is False else str(value))
        conn.execute("INSERT OR REPLACE INTO gold_settings VALUES (?, ?)", (key, text))


def request(conn: sqlite3.Connection, what: str) -> None:
    """Asks the running desk to do something on its next pass (only 'close_all' for now)."""
    conn.execute("INSERT OR REPLACE INTO gold_settings VALUES (?, '1')", (f"request_{what}",))


def take_request(conn: sqlite3.Connection, what: str) -> bool:
    return conn.execute("DELETE FROM gold_settings WHERE key = ?", (f"request_{what}",)).rowcount > 0


def from_env(env: dict | None = None) -> MT5Gold:
    env = env if env is not None else os.environ
    return MT5Gold(env.get("MT5_SYMBOL", ""), env.get("MT5_LOGIN", ""), env.get("MT5_PASSWORD", ""),
                   env.get("MT5_SERVER", ""), env.get("MT5_PATH", ""))


def today_profit(conn: sqlite3.Connection, with_open: bool = False) -> float:
    """Demo profit of gold desk trades closed today (UTC); with_open adds the live profit of trades still open."""
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    row = conn.execute("SELECT COALESCE(SUM(profit), 0) FROM gold_trades WHERE status='closed' AND closed_ts >= ?",
                       (start,)).fetchone()
    total = float(row[0])
    if with_open:
        total += float(conn.execute("SELECT COALESCE(SUM(profit), 0) FROM gold_trades WHERE status='open'").fetchone()[0])
    return total


def gold_session(now: datetime | None = None) -> tuple[bool, str]:
    """(market open, which session) for spot gold. Closed from Friday 21:00 to Sunday 22:00 UTC, and 21:00-22:00 daily."""
    now = now or datetime.now(timezone.utc)
    wd, h = now.weekday(), now.hour + now.minute / 60
    if (wd == 4 and h >= 21) or wd == 5 or (wd == 6 and h < 22):
        return False, "weekend: gold market closed"
    if 21 <= h < 22:
        return False, "daily break (21:00-22:00 UTC)"
    if 12 <= h < 16:
        return True, "London and New York overlap: the busiest hours"
    if 7 <= h < 12:
        return True, "London session"
    if 16 <= h < 21:
        return True, "New York session"
    return True, "Asian session: usually quieter"

