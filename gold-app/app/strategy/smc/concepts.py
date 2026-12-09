"""Smart Money Concepts as objective, causal building blocks. Every definition is written in docs/smc.md and
tested in tests/unit/test_smc_concepts.py.

Causality rule for everything here: a value reported for bar t uses only bars 0..t. A swing pivot at bar j with
`right` confirmation bars is only KNOWN from bar j + right onwards, and every consumer works with that time.

These are hypotheses, not edges. Whether any combination makes money after costs is decided by the comparison
tests (app/backtesting/compare.py), never by how a chart looks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

UP, DOWN = 1, -1


# --- 1. swing highs and lows --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Swing:
    kind: int           # UP = swing high, DOWN = swing low
    bar: int            # the pivot candle
    price: float        # its high (swing high) or low (swing low)
    known_at: int       # first bar at whose close the pivot is confirmed: bar + right


def swings(high: np.ndarray, low: np.ndarray, left: int, right: int) -> list[Swing]:
    """Pivot rule. Swing high at j: high[j] > every high of the `left` bars before AND >= every high of the `right`
    bars after. Swing low mirrored. Confirmed (known) at bar j + right, never earlier. Sorted by known_at."""
    out: list[Swing] = []
    n = len(high)
    for j in range(left, n - right):
        hj, lj = high[j], low[j]
        if hj > high[j - left:j].max() and hj >= high[j + 1:j + right + 1].max():
            out.append(Swing(UP, j, float(hj), j + right))
        if lj < low[j - left:j].min() and lj <= low[j + 1:j + right + 1].min():
            out.append(Swing(DOWN, j, float(lj), j + right))
    out.sort(key=lambda s: (s.known_at, s.bar))
    return out


# --- 2-4. structure: BOS, CHoCH, protected swings -----------------------------------------------------------------
@dataclass
class Structure:
    """Per-bar structure state, all causal."""

    trend: np.ndarray            # +1 bullish, -1 bearish, 0 not established yet
    event: np.ndarray            # 0 none, +1 BOS up, -1 BOS down, +2 CHoCH up, -2 CHoCH down
    broken_level: np.ndarray     # the swing level the event closed beyond (nan when no event)
    protected: np.ndarray        # protected swing level for the current trend (nan when none)
    last_high: np.ndarray        # newest confirmed, unbroken swing high (nan when none)
    last_low: np.ndarray         # newest confirmed, unbroken swing low
    choch_invalidated: np.ndarray  # True on the bar a fresh CHoCH is invalidated (close beyond its protected swing)
    swing_high_bar: np.ndarray   # pivot bar of the newest confirmed swing high, broken or not (-1 when none)
    swing_low_bar: np.ndarray    # same for swing lows


def structure(df: pd.DataFrame, atr_: pd.Series, left: int, right: int, buffer_atr: float = 0.0) -> Structure:
    """Break of Structure / Change of Character with close-based confirmation.

    - Candidate levels: the newest confirmed swing high and swing low that have not been broken yet.
    - Up-break at bar t: close[t] > swing high + buffer_atr * ATR[t-1]. Down-break mirrored.
    - If the trend was bearish, an up-break is a CHoCH (+2); otherwise (bullish, or not yet established) it is a
      BOS (+1). The first break of all only establishes the trend (BOS), because a CHoCH needs a prior structure.
    - Protected swing after an up-break: the newest confirmed swing low at that moment (the low the break leg
      started from). A CHoCH is invalidated if, before any BOS confirms the new direction, a candle CLOSES beyond
      its protected swing; the trend then returns to the previous direction.
    """
    o_close = df["close"].to_numpy(float)
    n = len(o_close)
    a = atr_.to_numpy(float)
    sw = swings(df["high"].to_numpy(float), df["low"].to_numpy(float), left, right)
    trend = np.zeros(n, dtype=int)
    event = np.zeros(n, dtype=int)
    broken = np.full(n, np.nan)
    protected = np.full(n, np.nan)
    last_h = np.full(n, np.nan)
    last_l = np.full(n, np.nan)
    inval = np.zeros(n, dtype=bool)
    sh_bar = np.full(n, -1, dtype=int)
    sl_bar = np.full(n, -1, dtype=int)
    last_sh = last_sl = -1
    k = 0
    cur_h: float | None = None
    cur_l: float | None = None
    t_now = 0
    prot: float | None = None
    choch_pending = False          # a CHoCH waiting for a BOS in its direction
    prev_trend = 0
    for t in range(n):
        while k < len(sw) and sw[k].known_at <= t:
            if sw[k].kind == UP:
                cur_h, last_sh = sw[k].price, sw[k].bar
            else:
                cur_l, last_sl = sw[k].price, sw[k].bar
            k += 1
        buf = buffer_atr * a[t - 1] if t > 0 and np.isfinite(a[t - 1]) else 0.0
        c = o_close[t]
        if choch_pending and prot is not None and ((t_now > 0 and c < prot) or (t_now < 0 and c > prot)):
            inval[t] = True
            t_now, choch_pending, prot = prev_trend, False, None
        if cur_h is not None and c > cur_h + buf:
            choch = t_now == DOWN
            event[t], broken[t] = (2 if choch else 1), cur_h
            if choch:
                prev_trend, choch_pending = t_now, True
            else:
                choch_pending = False          # a BOS in the trend's direction confirms it
            t_now, prot, cur_h = UP, cur_l, None
        elif cur_l is not None and c < cur_l - buf:
            choch = t_now == UP
            event[t], broken[t] = (-2 if choch else -1), cur_l
            if choch:
                prev_trend, choch_pending = t_now, True
            else:
                choch_pending = False
            t_now, prot, cur_l = DOWN, cur_h, None
        trend[t] = t_now
        sh_bar[t], sl_bar[t] = last_sh, last_sl
        protected[t] = np.nan if prot is None else prot
        last_h[t] = np.nan if cur_h is None else cur_h
        last_l[t] = np.nan if cur_l is None else cur_l
    return Structure(trend, event, broken, protected, last_h, last_l, inval, sh_bar, sl_bar)


# --- 5-7. equal highs/lows, liquidity pools, sweeps ---------------------------------------------------------------
@dataclass
class Pool:
    side: int            # UP = buy-side liquidity (above highs), DOWN = sell-side (below lows)
    price: float
    known_at: int
    equal: bool          # True for equal highs / equal lows (two or more swings within the tolerance)
    swept_at: int | None = None
    touches: list[int] = field(default_factory=list)
    broken_at: int | None = None     # first bar after known_at that trades through the level (see mark_breaks)


def liquidity_pools(df: pd.DataFrame, atr_: pd.Series, left: int, right: int, eq_tol_atr: float = 0.1,
                    eq_lookback: int = 50) -> list[Pool]:
    """Every confirmed swing high is a buy-side pool, every swing low a sell-side pool. Two swings of the same kind
    within `eq_lookback` bars whose prices differ by at most eq_tol_atr * ATR form an EQUAL high/low pool at the
    more extreme of the two prices, known when the second swing is confirmed."""
    a = atr_.to_numpy(float)
    pools: list[Pool] = []
    seen: list[Swing] = []
    for s in swings(df["high"].to_numpy(float), df["low"].to_numpy(float), left, right):
        tol = eq_tol_atr * a[s.known_at] if np.isfinite(a[s.known_at]) else 0.0
        match = None
        for p in reversed(seen):                 # swings come in bar order: stop once beyond the lookback
            if s.bar - p.bar > eq_lookback:
                break
            if p.kind == s.kind and abs(p.price - s.price) <= tol:
                match = p
                break
        if match is not None:
            level = max(match.price, s.price) if s.kind == UP else min(match.price, s.price)
            pools.append(Pool(s.kind, level, s.known_at, True, touches=[match.bar, s.bar]))
        else:
            pools.append(Pool(s.kind, s.price, s.known_at, False, touches=[s.bar]))
        seen.append(s)
    return pools


@dataclass(frozen=True)
class Sweep:
    bar: int
    side: int            # DOWN = sell-side liquidity swept (bullish sweep), UP = buy-side swept (bearish)
    level: float
    extreme: float       # the wick's furthest price (the structural invalidation point for a trade)
    equal: bool


def sweeps(df: pd.DataFrame, atr_: pd.Series, pools: list[Pool], max_pen_atr: float = 1.0,
           max_age: int = 200) -> list[Sweep]:
    """A sweep of a sell-side pool at bar t: low[t] < level, level - low[t] <= max_pen_atr * ATR[t-1], and
    close[t] > level (back inside). Only pools known before t (known_at < t) and not yet swept or closed through
    count; a CLOSE beyond a pool without coming back removes it (that is a break, not a sweep). Mirrored for highs.
    Each pool is swept at most once."""
    h, lo, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    a = atr_.to_numpy(float)
    live: list[Pool] = []
    out: list[Sweep] = []
    k = 0
    order = sorted(pools, key=lambda p: p.known_at)
    for t in range(1, len(c)):
        while k < len(order) and order[k].known_at < t:
            live.append(order[k])
            k += 1
        if not np.isfinite(a[t - 1]):
            continue
        pen = max_pen_atr * a[t - 1]
        keep: list[Pool] = []
        for p in live:
            if t - p.known_at > max_age:
                continue
            if p.side == DOWN and lo[t] < p.price:
                if c[t] > p.price and p.price - lo[t] <= pen:
                    p.swept_at = t
                    out.append(Sweep(t, DOWN, p.price, float(lo[t]), p.equal))
                continue                    # swept or broken: the pool is used up either way
            if p.side == UP and h[t] > p.price:
                if c[t] < p.price and h[t] - p.price <= pen:
                    p.swept_at = t
                    out.append(Sweep(t, UP, p.price, float(h[t]), p.equal))
                continue
            keep.append(p)
        live = keep
    return out


def mark_breaks(pools: list[Pool], df: pd.DataFrame) -> None:
    """Sets each pool's broken_at: the first bar after known_at whose high (buy-side) reaches or whose low
    (sell-side) reaches the level; len(df) when that never happens. open_pools then needs no rescan per bar."""
    h, lo = df["high"].to_numpy(float), df["low"].to_numpy(float)
    n = len(h)
    for p in pools:
        i, step = p.known_at + 1, 64
        p.broken_at = n
        while i < n:
            seg = h[i:i + step] >= p.price if p.side == UP else lo[i:i + step] <= p.price
            if seg.any():
                p.broken_at = i + int(np.argmax(seg))
                break
            i, step = i + step, step * 4


def open_pools(pools: list[Pool], t: int, side: int, price: float, df: pd.DataFrame) -> list[float]:
    """Pool levels on `side` of `price`, known before t and not traded through by bar t (opposing targets)."""
    h, lo = df["high"].to_numpy(float), df["low"].to_numpy(float)
    out = []
    for p in pools:
        if p.side != side or p.known_at >= t:
            continue
        if p.broken_at is not None:               # precomputed: not traded through by t <=> broken after t
            if p.broken_at > t and (p.price > price if side == UP else p.price < price):
                out.append(p.price)
            continue
        seg = slice(p.known_at + 1, t + 1)
        if side == UP and p.price > price and (h[seg].max(initial=-np.inf) < p.price):
            out.append(p.price)
        if side == DOWN and p.price < price and (lo[seg].min(initial=np.inf) > p.price):
            out.append(p.price)
    return sorted(out, reverse=side == DOWN)


# --- 8, 9, 13. displacement, Fair Value Gaps, order blocks --------------------------------------------------------
def displacement(df: pd.DataFrame, atr_: pd.Series, body_atr: float = 1.0, body_ratio: float = 0.6) -> np.ndarray:
    """+1 / -1 on a displacement candle: |close - open| >= body_atr * ATR of the PREVIOUS bar and the body is at
    least body_ratio of the candle's range. 0 otherwise."""
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    a_prev = atr_.shift(1).to_numpy(float)
    body = np.abs(c - o)
    rng = np.where(h - lo > 0, h - lo, np.nan)
    ok = (body >= body_atr * a_prev) & (body / rng >= body_ratio)
    return np.where(ok & (c > o), UP, np.where(ok & (c < o), DOWN, 0))


@dataclass
class Zone:
    kind: str            # "FVG" or "OB"
    side: int            # UP = bullish zone (support), DOWN = bearish
    bottom: float
    top: float
    created: int         # bar at whose close the zone is known
    source_bar: int      # middle candle (FVG) or the order-block candle (OB)
    state: str = "fresh"     # fresh -> partial -> filled; or invalidated
    touched_at: int | None = None

    def update(self, high: float, low: float, close: float, t: int) -> None:
        """Bullish: partial when low enters the zone, filled when low reaches the bottom, invalidated when a candle
        CLOSES below the bottom. Bearish mirrored."""
        if self.state in ("filled", "invalidated") or t <= self.created:
            return
        if self.side == UP:
            if close < self.bottom:
                self.state = "invalidated"
            elif low <= self.bottom:
                self.state = "filled"
            elif low <= self.top:
                self.state = "partial"
        else:
            if close > self.top:
                self.state = "invalidated"
            elif high >= self.top:
                self.state = "filled"
            elif high >= self.bottom:
                self.state = "partial"
        if self.state != "fresh" and self.touched_at is None:
            self.touched_at = t


def fair_value_gaps(df: pd.DataFrame, atr_: pd.Series, min_gap_atr: float = 0.2) -> list[Zone]:
    """Three-candle rule at bar t (candles t-2, t-1, t). Bullish FVG: low[t] > high[t-2] and the gap is at least
    min_gap_atr * ATR[t-1]; zone = [high[t-2], low[t]]. Bearish: high[t] < low[t-2]; zone = [high[t], low[t-2]].
    Known at the close of bar t."""
    h, lo = df["high"].to_numpy(float), df["low"].to_numpy(float)
    a = atr_.to_numpy(float)
    out = []
    for t in range(2, len(h)):
        if not np.isfinite(a[t - 1]):
            continue
        m = min_gap_atr * a[t - 1]
        if lo[t] - h[t - 2] >= max(m, 1e-12):
            out.append(Zone("FVG", UP, float(h[t - 2]), float(lo[t]), t, t - 1))
        if lo[t - 2] - h[t] >= max(m, 1e-12):
            out.append(Zone("FVG", DOWN, float(h[t]), float(lo[t - 2]), t, t - 1))
    return out


def order_blocks(df: pd.DataFrame, disp: np.ndarray, st: Structure, max_leg: int = 10) -> list[Zone]:
    """Bullish order block: the LAST bearish candle (close < open) before a bullish displacement candle, where that
    displacement leg leads to an up-break of structure (BOS or CHoCH) within `max_leg` bars of the order-block
    candle. Zone = that candle's [low, high]. Known at the break bar (never earlier). Bearish mirrored.
    A plain last-opposite candle without displacement AND a structure break is not an order block."""
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    out = []
    used: set[tuple[int, int]] = set()
    for t in np.nonzero(st.event)[0]:
        side = UP if st.event[t] > 0 else DOWN
        for d in range(t, max(t - max_leg, 0) - 1, -1):          # newest displacement in the leg, at or before t
            if disp[d] == side:
                break
        else:
            continue
        j = d - 1
        while j >= max(t - max_leg, 0) and not ((c[j] < o[j]) if side == UP else (c[j] > o[j])):
            j -= 1
        if j < max(t - max_leg, 0) or (side, j) in used:
            continue
        used.add((side, j))
        out.append(Zone("OB", side, float(lo[j]), float(h[j]), int(t), int(j)))
    return out


# --- 10. premium / discount ----------------------------------------------------------------------------------------
def dealing_range(st_ext: Structure, t: int, high: np.ndarray, low: np.ndarray) -> tuple[float, float] | None:
    """The dealing range at bar t, from the external structure: low = the lowest low from the newest confirmed
    external swing low's pivot bar to t; high = the highest high from the newest confirmed external swing high's
    pivot bar to t. So a bound that price has traded beyond moves with it, and the range is rebuilt each time a
    new external swing is confirmed (that is when the old range expires). None until both swings exist."""
    hb, lb = int(st_ext.swing_high_bar[t]), int(st_ext.swing_low_bar[t])
    if hb < 0 or lb < 0:
        return None
    hi, lo = float(high[hb:t + 1].max()), float(low[lb:t + 1].min())
    return (lo, hi) if hi > lo else None


def zone_of(price: float, rng: tuple[float, float] | None) -> str:
    """'discount' below the 50% level of the dealing range, 'premium' above, 'equilibrium' within +-5%,
    'outside' beyond the range, 'none' without a range."""
    if rng is None:
        return "none"
    lo, hi = rng
    if price < lo or price > hi:
        return "outside"
    pos = (price - lo) / (hi - lo)
    if abs(pos - 0.5) <= 0.05:
        return "equilibrium"
    return "discount" if pos < 0.5 else "premium"


# --- 11. higher-timeframe bias ------------------------------------------------------------------------------------
BIASES = ("bullish", "bearish", "ranging", "uncertain")


def htf_bias(st: Structure, min_bars: int, flip_window: int = 12) -> np.ndarray:
    """Per higher-timeframe candle: 'uncertain' before `min_bars` candles or before any structure exists;
    'ranging' when the last two structure events point in opposite directions within `flip_window` candles
    (CHoCH back and forth); otherwise the structure trend ('bullish' / 'bearish')."""
    n = len(st.trend)
    out = np.array(["uncertain"] * n, dtype=object)
    last_events: list[tuple[int, int]] = []
    for t in range(n):
        if st.event[t] != 0:
            last_events.append((t, int(np.sign(st.event[t]))))
            last_events = last_events[-2:]
        if t + 1 < min_bars or st.trend[t] == 0:
            continue
        if len(last_events) == 2 and last_events[0][1] != last_events[1][1] \
                and last_events[1][0] - last_events[0][0] <= flip_window and t - last_events[1][0] <= flip_window:
            out[t] = "ranging"
        else:
            out[t] = "bullish" if st.trend[t] > 0 else "bearish"
    return out


def align_closed(htf: pd.DataFrame, htf_values: np.ndarray, htf_seconds: int, ltf_index: pd.DatetimeIndex,
                 ltf_seconds: int) -> np.ndarray:
    """Maps a higher-timeframe value onto lower-timeframe bars using ONLY higher-timeframe candles that have
    CLOSED by the time the lower-timeframe bar closes (close time = open time + duration)."""
    if len(htf) == 0:
        return np.array(["uncertain"] * len(ltf_index), dtype=object)
    h_close = htf.index + pd.Timedelta(seconds=htf_seconds)
    l_close = ltf_index + pd.Timedelta(seconds=ltf_seconds)
    pos = np.searchsorted(h_close.to_numpy(), l_close.to_numpy(), side="right") - 1
    out = np.array(["uncertain"] * len(ltf_index), dtype=object)
    ok = pos >= 0
    out[ok] = htf_values[pos[ok]]
    return out


# --- 12. sessions -------------------------------------------------------------------------------------------------
SESSIONS = {"london": (7, 16), "new_york": (12, 21), "asia": (0, 7)}


def session_of(ts: pd.Timestamp) -> str:
    """Session by the candle's UTC opening hour (fixed UTC hours; no daylight-saving shift, documented)."""
    h = ts.hour
    if 12 <= h < 16:
        return "london_new_york"
    if 7 <= h < 12:
        return "london"
    if 16 <= h < 21:
        return "new_york"
    return "asia"


def in_sessions(index: pd.DatetimeIndex, allowed: tuple[str, ...]) -> np.ndarray:
    hours = index.hour.to_numpy()
    ok = np.zeros(len(index), dtype=bool)
    for name in allowed:
        lo, hi = SESSIONS[name]
        ok |= (hours >= lo) & (hours < hi)
    return ok
