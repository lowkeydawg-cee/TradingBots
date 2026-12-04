"""The gold desk: real-time gold advice with a 0-100 score, its track record, a loss-streak stop, and news.

Gold only. Every few minutes, on each timeframe you can pick (5m, 15m, 1h, 4h, 1D), the bot reads the latest
closed candles and writes one piece of advice:

    BUY / SELL / WAIT, with an entry, a stop, a target, a score from 0 to 100, and the reasons in words.

How the score is made (nothing in it is invented):
  strength   how strongly the signals agree: the trend (200-bar average and its slope), the faster averages
             (20 over 50), momentum (RSI), a pullback inside a trend, and the news mood (1h and slower only)
  track      how often this same kind of setup (same direction, similar strength) reached its target before its
             stop on this timeframe's own history, after costs. Fewer than 20 past cases counts as a coin flip.
  score    = half strength, half track record. BUY or SELL needs a score of 60 or more, and at least 20 past
             cases. 75 or more is a "high confidence" alert. Nothing is ever called guaranteed: no trade is.

It also says WAIT, whatever the score, when a big US announcement (Fed, inflation, jobs) is due soon, or when
the timeframe is paused after 4 losses in a row. A paused timeframe keeps watching and resumes on its own once
6 more candles have closed and a setup scores 70 or more, or when you resume it by hand.

Every piece of advice is saved (table ``gold_advice``) and checked later against what the price did: won if the
target came first, lost if the stop did, or marked at the price after 48 candles. That is the demo track record,
in "R" (1R = the distance to the stop) and in demo dollars risking $100 a trade.

Prices: spot gold (XAU/USD, 24 hours a day on weekdays) from a free OANDA practice account, or GLD (the gold
fund) from Alpaca in US hours, or simulated prices offline. Demo money only: nothing here places an order.
Not financial advice.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd

TIMEFRAMES = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1D": 1440}       # label -> minutes
OANDA_GRANULARITY = {"5m": "M5", "15m": "M15", "1h": "H1", "4h": "H4", "1D": "D"}
BARS = 2000                        # candles fetched per timeframe (history for the track record)
MIN_SCORE = 60                     # BUY or SELL needs at least this
HIGH_SCORE = 75                    # "high confidence" alert
RESUME_SCORE = 70                  # a paused timeframe resumes on a setup this good
LOSS_STREAK = 4                    # losses in a row that pause a timeframe
COOLDOWN_BARS = 6                  # candles to wait after a pause before it may resume
STOP_ATR, TARGET_ATR = 1.5, 2.5    # stop and target, in average candle ranges (ATR)
HORIZON = 48                       # candles an advice has to play out
MIN_CASES = 20                     # past cases needed before the track record counts
RISK_USD = 100.0                   # demo dollars at risk per advice (1% of $10,000)
SPREAD_BPS = {"oanda": 2.0, "alpaca": 1.5, "sim": 2.0, "mt5": 2.5, "yahoo": 2.5}   # round-trip cost estimate per side, in basis points
EVENT_WINDOW = {"5m": 60, "15m": 60, "1h": 120, "4h": 240, "1D": 720}  # minutes before a big event to stand aside


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------
def parse_oanda(payload: dict) -> pd.DataFrame:
    """OANDA v3 candles JSON -> closed candles (open, high, low, close, volume), indexed by candle start (UTC)."""
    rows = []
    for c in payload.get("candles", []):
        if not c.get("complete", False):
            continue                                       # the candle still forming is never used
        m = c.get("mid") or {}
        rows.append((pd.Timestamp(c["time"]).tz_convert("UTC") if pd.Timestamp(c["time"]).tzinfo
                     else pd.Timestamp(c["time"], tz="UTC"),
                     float(m["o"]), float(m["h"]), float(m["l"]), float(m["c"]), float(c.get("volume", 0))))
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"]).set_index("time")
    return df.sort_index()


class OandaGold:
    """Spot gold (XAU/USD) from OANDA's REST API. A free practice account's token is enough (OANDA_TOKEN in .env)."""

    name = "oanda"

    def __init__(self, token: str, env: str = "practice") -> None:
        self.token = token
        self.base = "https://api-fxpractice.oanda.com" if env == "practice" else "https://api-fxtrade.oanda.com"

    def candles(self, tf: str, count: int = BARS) -> pd.DataFrame:
        q = urllib.parse.urlencode({"granularity": OANDA_GRANULARITY[tf], "count": min(count, 5000), "price": "M"})
        req = urllib.request.Request(f"{self.base}/v3/instruments/XAU_USD/candles?{q}",
                                     headers={"Authorization": f"Bearer {self.token}"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return parse_oanda(json.loads(resp.read()))


YAHOO_RANGE = {"5m": ("5m", "60d"), "15m": ("15m", "60d"), "1h": ("1h", "730d"), "4h": ("1h", "730d"),
               "1D": ("1d", "10y")}


def parse_yahoo(payload: dict, minutes: int, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Yahoo chart JSON -> closed candles (UTC). 4-hour candles are built from 1-hour ones; the forming one is dropped."""
    res = ((payload.get("chart") or {}).get("result") or [None])[0]
    if not res or not res.get("timestamp"):
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q.get(k) for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(res["timestamp"], unit="s", utc=True)).astype(float).dropna(
        subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0.0)
    df.index.name = "time"
    if minutes == 240:
        df = df.resample("4h", origin="epoch").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                                    "volume": "sum"}).dropna(subset=["close"])
    if minutes >= 1440:
        df.index = df.index.normalize()
    now = now or pd.Timestamp.now(tz="UTC")
    if len(df) and df.index[-1] + pd.Timedelta(minutes=minutes) > now:
        df = df.iloc[:-1]                                  # the candle still forming is never used
    return df[~df.index.duplicated(keep="last")].sort_index()


class YahooGold:
    """Gold futures (GC=F, nearly 24 hours on weekdays) from Yahoo Finance. Free, no account, works from anywhere.
    Futures sit a few dollars above spot gold, which doesn't matter for the signals. Advice only: no broker."""

    name = "yahoo"
    url = "https://query1.finance.yahoo.com/v8/finance/chart/GC=F"

    def candles(self, tf: str, count: int = BARS) -> pd.DataFrame:
        interval, rng = YAHOO_RANGE[tf]
        req = urllib.request.Request(f"{self.url}?{urllib.parse.urlencode({'interval': interval, 'range': rng})}",
                                     headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) trading-bot"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return parse_yahoo(json.loads(resp.read()), TIMEFRAMES[tf]).tail(count)


class AlpacaGold:
    """GLD (the gold fund) from Alpaca, US market hours only. Needs Alpaca paper keys in .env."""

    name = "alpaca"

    def __init__(self, key: str, secret: str, feed: str = "iex") -> None:
        from alpaca.data.enums import DataFeed
        from alpaca.data.historical import StockHistoricalDataClient
        self.client = StockHistoricalDataClient(key, secret)
        self.feed = DataFeed.IEX if feed == "iex" else DataFeed.SIP

    def candles(self, tf: str, count: int = BARS) -> pd.DataFrame:
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
        minutes = TIMEFRAMES[tf]
        frame = TimeFrame(1, TimeFrameUnit.Day) if minutes >= 1440 else (
            TimeFrame(minutes // 60, TimeFrameUnit.Hour) if minutes >= 60 else TimeFrame(minutes, TimeFrameUnit.Minute))
        days = math.ceil(count * minutes / 390) * 7 // 5 + 5 if minutes < 1440 else count * 7 // 5 + 5
        req = StockBarsRequest(symbol_or_symbols="GLD", timeframe=frame, feed=self.feed,
                               start=datetime.now(timezone.utc) - timedelta(days=days))
        df = self.client.get_stock_bars(req).df
        if df.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = df.xs("GLD", level="symbol") if "symbol" in df.index.names else df
        df = df[["open", "high", "low", "close", "volume"]].sort_index()
        last_start = df.index[-1]
        if last_start + pd.Timedelta(minutes=min(minutes, 390)) > pd.Timestamp.now(tz="UTC"):
            df = df.iloc[:-1]                              # still forming
        return df.tail(count)


class SimGold:
    """Simulated gold candles with trends, pullbacks and quiet spells, for offline demos and tests."""

    name = "sim"

    def __init__(self, seed: int = 11, end: pd.Timestamp | None = None) -> None:
        self.seed, self.end = seed, end

    def candles(self, tf: str, count: int = BARS) -> pd.DataFrame:
        minutes = TIMEFRAMES[tf]
        rng = np.random.default_rng(self.seed + minutes)
        end = (self.end or pd.Timestamp.now(tz="UTC")).floor(f"{minutes}min")
        idx = pd.date_range(end=end - pd.Timedelta(minutes=minutes), periods=count, freq=f"{minutes}min")
        scale = math.sqrt(minutes / 60)
        phase = np.sin(np.arange(count) / count * 5 * math.pi)                 # up, down, up...
        r = 0.0006 * scale * phase + rng.normal(0, 0.0025 * scale, count)
        close = 2_650 * np.exp(np.cumsum(r))
        opn = np.concatenate([[close[0]], close[:-1]])
        wick = np.abs(rng.normal(0, 0.0012 * scale, count)) * close
        df = pd.DataFrame({"open": opn, "high": np.maximum(opn, close) + wick, "low": np.minimum(opn, close) - wick,
                           "close": close, "volume": rng.integers(100, 1_000, count).astype(float)}, index=idx)
        df.index.name = "time"
        return df


def source_from_env(env: dict | None = None):
    """GOLD_SOURCE=mt5: MetaTrader 5 demo. oanda-demo: OANDA practice trading. Else OANDA prices if OANDA_TOKEN is set;
    alpaca: GLD (US hours); sim: simulated; otherwise free gold futures prices from Yahoo (no account)."""
    import os
    env = env if env is not None else os.environ
    want = env.get("GOLD_SOURCE", "").lower()
    if want == "mt5":
        import mt5_gold
        return mt5_gold.from_env(env)
    if want == "oanda-demo":                       # Linux-friendly: prices and demo trades on an OANDA practice account
        import oanda_gold
        return oanda_gold.from_env(env)
    if want in ("", "oanda") and env.get("OANDA_TOKEN"):
        return OandaGold(env["OANDA_TOKEN"], env.get("OANDA_ENV", "practice"))
    if want == "alpaca" and env.get("ALPACA_API_KEY") and env.get("ALPACA_SECRET_KEY"):
        return AlpacaGold(env["ALPACA_API_KEY"], env["ALPACA_SECRET_KEY"], env.get("ALPACA_DATA_FEED", "iex"))
    if want == "sim":
        return SimGold()
    return YahooGold()                             # free, no account, works from Rwanda: the default


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------
def indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Adds ema20/50/200, the 200's slope, RSI(14), ATR(14) and ATR(100) to OHLC candles."""
    out = df.copy()
    c = out["close"]
    for n in (20, 50, 200):
        out[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    out["slope"] = out["ema200"] - out["ema200"].shift(10)
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    out["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    out["rsi"] = out["rsi"].fillna(100.0)
    prev = c.shift(1)
    tr = pd.concat([out["high"] - out["low"], (out["high"] - prev).abs(), (out["low"] - prev).abs()], axis=1).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["atr100"] = tr.rolling(100, min_periods=20).mean()
    return out


def market_read(df: pd.DataFrame, minutes: int) -> dict:
    """Plain-words read of the market now: buyer/seller pressure, momentum, volatility, normal range, key levels."""
    ind = indicators(df)
    last = ind.iloc[-1]
    recent = ind.tail(20)
    span = (recent["high"] - recent["low"]).replace(0, np.nan)
    where = ((recent["close"] - recent["low"]) / span).mean()           # 1 = closing at the highs, 0 = at the lows
    up_share = float((recent["close"] > recent["open"]).mean())
    pressure = float(np.clip(0.5 * (where if pd.notna(where) else 0.5) + 0.5 * up_share, 0, 1))
    rsi = float(last["rsi"])
    momentum = ("overbought: may pause or pull back" if rsi >= 70 else "oversold: may bounce" if rsi <= 30 else
                "rising" if rsi >= 55 else "falling" if rsi <= 45 else "neutral")
    ratio = float(last["atr"] / last["atr100"]) if pd.notna(last["atr100"]) and last["atr100"] else 1.0
    vol = "expanding: bigger swings than usual" if ratio >= 1.3 else ("calm: smaller swings than usual" if ratio <= 0.75
                                                                     else "normal")
    per_day = max(1, round(1440 / minutes))
    day_range = float(last["atr"]) * math.sqrt(per_day) if minutes < 1440 else float(last["atr"])
    look = ind.tail(min(len(ind), max(50, per_day)))
    day = ind[ind.index >= ind.index[-1] - pd.Timedelta(days=1)] if minutes < 1440 else ind.tail(1)
    return {"price": float(last["close"]), "pressure": pressure,
            "pressure_words": "buyers in control" if pressure >= 0.6 else ("sellers in control" if pressure <= 0.4
                                                                         else "balanced"),
            "rsi": rsi, "momentum": momentum, "vol_ratio": ratio, "volatility": vol, "day_range": day_range,
            "resistance": float(look["high"].max()), "support": float(look["low"].min()),
            "day_high": float(day["high"].max()), "day_low": float(day["low"].min())}


def strength(row: pd.Series, news_mood: float = 0.0) -> tuple[float, list[str]]:
    """Signed agreement of the signals, -1 (strong sell) to +1 (strong buy), with the reasons in words."""
    parts, why = [], []
    price, atr = row["close"], max(row["atr"], 1e-9)
    above = price > row["ema200"]
    rising = row["slope"] > 0
    if above and rising:
        parts.append((0.35, 1.0)); why.append("trend up: above the 200-candle average, which is rising")
    elif not above and not rising:
        parts.append((0.35, -1.0)); why.append("trend down: below the 200-candle average, which is falling")
    else:
        parts.append((0.35, 0.0)); why.append("no clear trend")
    gap = float(np.clip((row["ema20"] - row["ema50"]) / atr, -1, 1))
    parts.append((0.25, gap))
    why.append("short-term averages point " + ("up" if gap > 0.2 else "down" if gap < -0.2 else "nowhere"))
    rsi = row["rsi"]
    mom = float(np.clip((rsi - 50) / 25, -1, 1))
    if above and rising and rsi < 35:
        mom = 0.8; why.append(f"oversold dip inside an uptrend (RSI {rsi:.0f})")
    elif not above and not rising and rsi > 65:
        mom = -0.8; why.append(f"overbought bounce inside a downtrend (RSI {rsi:.0f})")
    else:
        why.append(f"momentum {'strong' if rsi > 60 else 'weak' if rsi < 40 else 'neutral'} (RSI {rsi:.0f})")
    parts.append((0.25, mom))
    if news_mood:
        parts.append((0.15, float(np.clip(news_mood, -1, 1))))
        why.append(f"news mood {'positive' if news_mood > 0.15 else 'negative' if news_mood < -0.15 else 'mixed'} for gold")
    total = sum(w for w, _ in parts)
    s = sum(w * v for w, v in parts) / total
    ratio = row["atr"] / row["atr100"] if row["atr100"] and not math.isnan(row["atr100"]) else 1.0
    if ratio > 1.8:
        s *= 0.7
        why.append("volatility very high: score cut")
    elif ratio > 1.3:
        why.append("volatility expanding")
    elif ratio < 0.8:
        why.append("volatility quiet")
    return float(np.clip(s, -1, 1)), why


# ---------------------------------------------------------------------------
# Track record of a setup on history
# ---------------------------------------------------------------------------
def outcome(df: pd.DataFrame, i: int, side: int, entry: float, stop: float, target: float,
            horizon: int = HORIZON) -> tuple[str, float, int]:
    """('won' | 'lost' | 'expired', R, bars) for a trade opened at the close of candle i. Stop first if both in one candle."""
    risk = abs(entry - stop)
    for k in range(i + 1, min(i + 1 + horizon, len(df))):
        hi, lo = df["high"].iat[k], df["low"].iat[k]
        hit_stop = lo <= stop if side > 0 else hi >= stop
        hit_target = hi >= target if side > 0 else lo <= target
        if hit_stop:
            return "lost", -1.0, k - i
        if hit_target:
            return "won", abs(target - entry) / risk, k - i
    end = min(i + horizon, len(df) - 1)
    if end <= i:
        return "open", 0.0, 0
    return ("expired" if end - i >= horizon else "open"), side * (df["close"].iat[end] - entry) / risk, end - i


def history_table(df: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    """Every past candle's signal strength and what a trade on it would have done (after costs, in R)."""
    ind = indicators(df)
    rows = []
    for i in range(200, len(ind) - 1):
        row = ind.iloc[i]
        s, _ = strength(row)
        if abs(s) < 0.2:
            continue
        side = 1 if s > 0 else -1
        entry, atr = row["close"], row["atr"]
        stop, target = entry - side * STOP_ATR * atr, entry + side * TARGET_ATR * atr
        res, r, _ = outcome(ind, i, side, entry, stop, target)
        if res == "open":
            continue
        cost_r = 2 * cost_bps / 1e4 * entry / (STOP_ATR * atr)
        rows.append((side, abs(s), res, r - cost_r))
    return pd.DataFrame(rows, columns=["side", "strength", "result", "r"])


def track_record(hist: pd.DataFrame, side: int, s: float) -> tuple[float, int, float]:
    """(win rate, cases, average R after costs) of past setups with the same side and similar strength."""
    if hist.empty:
        return 0.5, 0, 0.0
    near = hist[(hist["side"] == side) & ((hist["strength"] - s).abs() <= 0.15)]
    if len(near) < MIN_CASES:
        return 0.5, len(near), 0.0
    return float((near["r"] > 0).mean()), len(near), float(near["r"].mean())


# ---------------------------------------------------------------------------
# Advice
# ---------------------------------------------------------------------------
@dataclass
class Advice:
    ts: float                      # close time of the candle it was made on
    tf: str
    source: str
    action: str                    # BUY / SELL / WAIT
    score: int
    price: float
    entry: float
    stop: float
    target: float
    reasons: list[str] = field(default_factory=list)
    win_rate: float = 0.5
    cases: int = 0
    cost_share: float = 0.0        # costs as a share of the target distance: high on short timeframes
    paused: bool = False

    @property
    def confidence(self) -> str:
        if self.action == "WAIT":
            return "wait"
        return "high confidence" if self.score >= HIGH_SCORE else "moderate"


def score_of(s: float, win_rate: float, cases: int, cost_share: float) -> int:
    """The 0-100 score: half signal strength, half past win rate; capped without enough history; costs subtract."""
    score = int(round(100 * (0.5 * abs(s) + 0.5 * win_rate)))
    if cases < MIN_CASES:
        score = min(score, MIN_SCORE - 1)
    if cost_share > 0.15:
        score = max(0, score - int(round(40 * (cost_share - 0.15))))
    return score


def action_of(s: float, score: int) -> str:
    return ("BUY" if s > 0 else "SELL") if score >= MIN_SCORE and abs(s) >= 0.35 else "WAIT"


def advise(df: pd.DataFrame, tf: str, source: str = "sim", news_mood: float = 0.0,
           event: str | None = None, paused: bool = False, hist: pd.DataFrame | None = None) -> Advice:
    """One piece of advice from closed candles ``df`` (oldest first)."""
    minutes = TIMEFRAMES[tf]
    ind = indicators(df)
    row = ind.iloc[-1]
    ts = (ind.index[-1] + pd.Timedelta(minutes=minutes)).timestamp()
    price = float(row["close"])
    if len(ind) < 210:
        return Advice(ts, tf, source, "WAIT", 0, price, price, price, price,
                      [f"warming up: {len(ind)} of 210 candles"])
    mood = news_mood if minutes >= 60 else 0.0
    s, why = strength(row, mood)
    side = 1 if s > 0 else -1
    atr = float(row["atr"])
    stop, target = price - side * STOP_ATR * atr, price + side * TARGET_ATR * atr
    cost_bps = SPREAD_BPS.get(source, 2.0)
    cost_share = 2 * cost_bps / 1e4 * price / (TARGET_ATR * atr)
    hist = history_table(df, cost_bps) if hist is None else hist
    wr, cases, avg_r = track_record(hist, side, abs(s))
    score = score_of(s, wr, cases, cost_share)
    if cases >= MIN_CASES:
        why.append(f"this setup reached its target {wr:.0%} of {cases} past times here (average {avg_r:+.2f}R after costs)")
    else:
        why.append(f"only {cases} similar past setups here: not enough history to trust it")
    if cost_share > 0.15:
        why.append(f"costs eat {cost_share:.0%} of the target on this timeframe")
    action = action_of(s, score)
    if action != "WAIT" and event:
        why.insert(0, f"standing aside: {event}")
        action = "WAIT"
    if action != "WAIT" and paused:
        why.insert(0, f"paused after {LOSS_STREAK} losses in a row: watching, not trading")
        action = "WAIT"
    if action == "WAIT" and not event and not paused and score < MIN_SCORE:
        why.insert(0, f"score {score} is under {MIN_SCORE}")
    return Advice(ts, tf, source, action, score, price, price, round(stop, 2), round(target, 2), why, wr, cases,
                  cost_share, paused)


# ---------------------------------------------------------------------------
# News and the economic calendar
# ---------------------------------------------------------------------------
CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
NEWS_URL = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
    {"q": "gold price OR XAUUSD OR Fed", "hl": "en-US", "gl": "US", "ceid": "US:en"})
GOLD_UP = ("rate cut", "cuts rates", "dovish", "safe haven", "safe-haven", "war", "tension", "geopolitic", "weaker dollar",
           "dollar falls", "dollar slips", "yields fall", "central bank buying", "record high", "inflation rises",
           "hotter inflation", "recession", "rally", "surges", "jumps", "climbs")
GOLD_DOWN = ("rate hike", "hikes rates", "hawkish", "stronger dollar", "dollar rises", "dollar gains", "yields rise",
             "yields climb", "risk-on", "sell-off", "selloff", "slumps", "falls", "drops", "tumbles", "slides", "ceasefire")


def parse_calendar(payload: list) -> list[dict]:
    """ForexFactory-style weekly calendar JSON -> high- and medium-impact US events with UTC times."""
    out = []
    for e in payload:
        if e.get("country") != "USD" or e.get("impact") not in ("High", "Medium"):
            continue
        try:
            when = pd.Timestamp(e["date"]).tz_convert("UTC")
        except Exception:
            continue
        out.append({"ts": when.timestamp(), "title": e.get("title", ""), "impact": e["impact"],
                    "forecast": e.get("forecast", ""), "previous": e.get("previous", "")})
    return sorted(out, key=lambda x: x["ts"])


def headline_mood(title: str) -> float:
    t = title.lower()
    up = sum(w in t for w in GOLD_UP)
    down = sum(w in t for w in GOLD_DOWN)
    if "gold" in t and up + down:                              # "gold falls" is about gold; "stocks fall" isn't
        return float(np.clip((up - down) / max(up + down, 1), -1, 1))
    return float(np.clip((up - down) * 0.5, -1, 1)) if ("fed" in t or "dollar" in t or "yield" in t) else 0.0


def parse_news(xml_text: str) -> list[dict]:
    try:
        from defusedxml.ElementTree import fromstring      # hardened against hostile XML, when installed
    except ImportError:
        if "<!ENTITY" in xml_text:                          # a news feed never needs entity definitions
            raise ValueError("refusing a feed that defines XML entities")
        from xml.etree.ElementTree import fromstring
    root = fromstring(xml_text)
    out = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        try:
            ts = parsedate_to_datetime(item.findtext("pubDate") or "").timestamp()
        except Exception:
            ts = time.time()
        out.append({"ts": ts, "title": title, "link": (item.findtext("link") or "").strip(),
                    "mood": headline_mood(title)})
    return out


def news_mood(news: list[dict], now: float, hours: float = 12) -> float:
    """Average mood of the last ``hours`` of headlines that say anything, -1 to +1. A rough guide, not a forecast."""
    recent = [n["mood"] for n in news if now - hours * 3600 <= n["ts"] <= now and n["mood"]]
    return float(np.mean(recent)) if len(recent) >= 3 else 0.0


def next_event(events: list[dict], now: float, tf: str) -> str | None:
    """'CPI m/m in 35 min' when a high-impact US event is due inside this timeframe's window, else None."""
    window = EVENT_WINDOW[tf] * 60
    for e in events:
        if e["impact"] == "High" and now <= e["ts"] <= now + window:
            return f"{e['title']} in {int((e['ts'] - now) // 60)} min"
        if e["impact"] == "High" and now - 900 <= e["ts"] < now:
            return f"{e['title']} just came out"
    return None


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "gold-desk/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "gold-desk/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", "replace")


# ---------------------------------------------------------------------------
# The journal: every advice, checked later; the loss-streak stop
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS gold_advice (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL, tf TEXT NOT NULL, source TEXT, action TEXT NOT NULL, score INTEGER,
    price REAL, entry REAL, stop REAL, target REAL, reasons TEXT, win_rate REAL, cases INTEGER,
    cost_share REAL, paused INTEGER DEFAULT 0,
    result TEXT DEFAULT 'open',          -- open / won / lost / expired (BUY and SELL only; WAIT stays 'wait')
    r REAL, usd REAL, closed_ts REAL,
    UNIQUE (ts, tf, source)
);
CREATE TABLE IF NOT EXISTS gold_bars (
    tf TEXT, source TEXT, ts REAL, open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (tf, source, ts)
);
CREATE TABLE IF NOT EXISTS gold_state (
    tf TEXT PRIMARY KEY, paused INTEGER DEFAULT 0, paused_ts REAL, streak INTEGER DEFAULT 0, note TEXT,
    resume_request INTEGER DEFAULT 0, resumed_ts REAL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS gold_events (ts REAL, title TEXT, impact TEXT, forecast TEXT, previous TEXT,
    PRIMARY KEY (ts, title));
CREATE TABLE IF NOT EXISTS gold_news (ts REAL, title TEXT PRIMARY KEY, link TEXT, mood REAL);
CREATE TABLE IF NOT EXISTS gold_alerts (key TEXT PRIMARY KEY, ts REAL);
CREATE TABLE IF NOT EXISTS gold_heartbeat (id INTEGER PRIMARY KEY CHECK (id = 1), ts REAL, source TEXT, note TEXT);
"""


def connect(path: str) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


def save_bars(conn: sqlite3.Connection, tf: str, source: str, df: pd.DataFrame, keep: int = 400) -> None:
    rows = [(tf, source, t.timestamp(), *map(float, r)) for t, r in
            zip(df.index, df[["open", "high", "low", "close", "volume"]].to_numpy())][-keep:]
    conn.executemany("INSERT OR REPLACE INTO gold_bars VALUES (?,?,?,?,?,?,?,?)", rows)
    if rows:
        conn.execute("DELETE FROM gold_bars WHERE tf=? AND source=? AND ts < ?", (tf, source, rows[0][2]))


def save_advice(conn: sqlite3.Connection, a: Advice) -> bool:
    """Saves the advice once per candle; returns False when this candle was already advised."""
    d = asdict(a)
    d["reasons"] = json.dumps(a.reasons)
    d["paused"] = int(a.paused)
    d["result"] = "open" if a.action in ("BUY", "SELL") else "wait"
    cols = list(d)
    cur = conn.execute(f"INSERT OR IGNORE INTO gold_advice ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                       tuple(d.values()))
    return cur.rowcount > 0


def evaluate(conn: sqlite3.Connection, tf: str, source: str, df: pd.DataFrame) -> list[tuple]:
    """Checks open BUY/SELL advice against the candles since; returns (id, result, R) for those that finished."""
    minutes = TIMEFRAMES[tf]
    done = []
    closes_at = np.array([(t + pd.Timedelta(minutes=minutes)).timestamp() for t in df.index])   # each candle's close
    for aid, ts, action, entry, stop, target in conn.execute(
            "SELECT id, ts, action, entry, stop, target FROM gold_advice WHERE tf=? AND source=? AND result='open' "
            "ORDER BY ts", (tf, source)).fetchall():
        i = int(np.searchsorted(closes_at, ts, side="right")) - 1          # the candle the advice was made on
        if i < 0 or i >= len(df) - 1:
            continue
        side = 1 if action == "BUY" else -1
        res, r, _ = outcome(df, i, side, entry, stop, target)
        if res == "open":
            continue
        cost_r = 2 * SPREAD_BPS.get(source, 2.0) / 1e4 * entry / abs(entry - stop)
        r -= cost_r
        conn.execute("UPDATE gold_advice SET result=?, r=?, usd=?, closed_ts=? WHERE id=?",
                     (res, round(r, 3), round(r * RISK_USD, 2), time.time(), aid))
        done.append((aid, res, r))
    return done


def losing_streak(conn: sqlite3.Connection, tf: str) -> int:
    """Losses in a row on this timeframe, counting back from the newest finished advice since the last resume."""
    row = conn.execute("SELECT resumed_ts FROM gold_state WHERE tf=?", (tf,)).fetchone()
    since = row[0] if row and row[0] is not None else float("-inf")
    streak = 0
    for (r,) in conn.execute("SELECT r FROM gold_advice WHERE tf=? AND result IN ('won','lost','expired') AND ts > ? "
                             "ORDER BY ts DESC", (tf, since)):
        if r is not None and r <= 0:
            streak += 1
        else:
            break
    return streak


def guard(conn: sqlite3.Connection, tf: str, now: float, candidate_score: int) -> tuple[bool, str | None]:
    """(paused now, alert text or None). Pauses after LOSS_STREAK losses; resumes on a good setup or by hand."""
    row = conn.execute("SELECT paused, paused_ts, resume_request FROM gold_state WHERE tf=?", (tf,)).fetchone()
    paused, paused_ts, resume = (bool(row[0]), row[1], bool(row[2])) if row else (False, None, False)
    streak = losing_streak(conn, tf)
    if not paused and streak >= LOSS_STREAK:
        conn.execute("INSERT INTO gold_state (tf, paused, paused_ts, streak, note, resume_request) VALUES (?,1,?,?,?,0) "
                     "ON CONFLICT(tf) DO UPDATE SET paused=1, paused_ts=excluded.paused_ts, streak=excluded.streak, "
                     "note=excluded.note, resume_request=0", (tf, now, streak, f"{streak} losses in a row"))
        return True, f"Gold {tf}: paused after {streak} losses in a row. Still watching; it resumes when conditions improve."
    if paused:
        waited = paused_ts is None or now - paused_ts >= COOLDOWN_BARS * TIMEFRAMES[tf] * 60
        if resume or (waited and candidate_score >= RESUME_SCORE):
            why = "you resumed it" if resume else f"a setup scored {candidate_score}"
            # a fresh start: losses before now no longer count toward the next pause
            conn.execute("UPDATE gold_state SET paused=0, streak=0, note=?, resume_request=0, resumed_ts=? WHERE tf=?",
                         (f"resumed: {why}", now, tf))
            return False, f"Gold {tf}: resumed ({why})."
        return True, None
    conn.execute("INSERT INTO gold_state (tf, streak) VALUES (?, ?) ON CONFLICT(tf) DO UPDATE SET streak=excluded.streak",
                 (tf, streak))
    return False, None


def request_resume(conn: sqlite3.Connection, tf: str) -> None:
    conn.execute("UPDATE gold_state SET resume_request=1 WHERE tf=?", (tf,))


def once(conn: sqlite3.Connection, key: str, now: float) -> bool:
    """True the first time ``key`` is seen, so the same alert never goes out twice."""
    return conn.execute("INSERT OR IGNORE INTO gold_alerts VALUES (?, ?)", (key, now)).rowcount > 0


def track_summary(conn: sqlite3.Connection, tf: str | None = None) -> pd.DataFrame:
    """Finished advice by score band: how many, how often right, average R, demo dollars."""
    q = "SELECT tf, score, result, r, usd FROM gold_advice WHERE result IN ('won','lost','expired')"
    df = pd.read_sql(q + (" AND tf=?" if tf else ""), conn, params=(tf,) if tf else ())
    if df.empty:
        return pd.DataFrame(columns=["band", "advice", "right", "avg R", "demo $"])
    df["band"] = pd.cut(df["score"], [0, 59, 74, 100], labels=["under 60", "60-74", "75+"], include_lowest=True)
    g = df.groupby("band", observed=True)
    return pd.DataFrame({"advice": g.size(), "right": g["r"].apply(lambda s: float((s > 0).mean())),
                         "avg R": g["r"].mean().round(2), "demo $": g["usd"].sum().round(2)}).reset_index()
