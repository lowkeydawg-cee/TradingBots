"""SMC structure-and-liquidity strategy (research). Combines the objective concepts in concepts.py into a
setup that is either fully met or NO_TRADE. It never places anything: its proposals go through the same
deterministic risk engine (and backtester rules) as every other strategy.

Long setup at the close of setup-timeframe bar t (short is the mirror image):
 1. Higher-timeframe bias (H4 external structure, closed candles only) is bullish.
 2. A sell-side liquidity pool (swing low or equal lows) was swept at bar s, within `setup_window` bars.
 3. A bullish internal BOS or CHoCH closed at bar b, with s <= b <= t, and was not invalidated since.
 4. A bullish FVG or order block formed between s and t and was fresh (untouched) until bar t.
 5. Retest confirmation at t: price trades into that zone and the candle closes bullish above the zone's bottom
    (setup-timeframe confirmation; M15 confirmation is used only where M15 history exists, see docs/smc.md).
 6. Entry (close of t) is inside the zone or at most `entry_tol_atr` ATR above it, and in the DISCOUNT half of
    the external dealing range.
 7. Stop beyond the sweep's extreme by `stop_buffer_atr` ATR (structural invalidation).
 8. Target: the nearest unswept buy-side pool giving at least `min_rr`; otherwise `fallback_rr` x risk when
    `allow_rr_fallback`, else NO_TRADE.
 9. Session, data gaps, abnormal volatility and the news blackout all pass.
If any condition is missing, ambiguous or the data is incomplete: NO_TRADE, with reason codes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.domain.enums import Decision, Granularity
from app.indicators.volatility import atr, percentile_rank
from app.risk.news_blackout import NewsBlackout
from app.strategy.smc import concepts as smc
from app.strategy.smc.concepts import DOWN, UP

STRATEGY_ID = "smc_liquidity"
VERSION = "1.0.0"


class SMCParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    internal_left: int = Field(default=2, ge=1, le=10)      # pivot lengths for internal structure
    internal_right: int = Field(default=2, ge=1, le=10)
    external_left: int = Field(default=5, ge=2, le=30)      # and for external structure / dealing range
    external_right: int = Field(default=5, ge=2, le=30)
    htf_left: int = Field(default=3, ge=1, le=20)           # pivots on the higher timeframe (bias)
    htf_right: int = Field(default=3, ge=1, le=20)
    bos_buffer_atr: float = Field(default=0.05, ge=0, le=2)
    eq_tol_atr: float = Field(default=0.1, ge=0, le=1)
    max_sweep_pen_atr: float = Field(default=1.0, gt=0, le=5)
    min_fvg_atr: float = Field(default=0.2, ge=0, le=3)
    disp_body_atr: float = Field(default=1.0, gt=0, le=5)
    disp_body_ratio: float = Field(default=0.6, gt=0, le=1)
    ob_max_leg: int = Field(default=10, ge=2, le=50)
    setup_window: int = Field(default=24, ge=3, le=200)     # bars from sweep to entry
    entry_tol_atr: float = Field(default=0.5, ge=0, le=3)
    stop_buffer_atr: float = Field(default=0.2, ge=0, le=3)
    min_rr: float = Field(default=2.0, gt=0, le=10)
    allow_rr_fallback: bool = True
    fallback_rr: float = Field(default=2.0, gt=0, le=10)
    require_discount: bool = True
    sessions: tuple[str, ...] = ("london", "new_york")
    max_vol_pct: float = Field(default=0.95, gt=0, le=1)    # reject the top 5% of volatility (ATR/price rank)
    atr_n: int = Field(default=14, ge=5, le=100)
    htf_min_bars: int = Field(default=60, ge=10)
    quality_window: int = Field(default=48, ge=5)
    max_hold_bars: int = Field(default=72, ge=1)            # read by the backtester

    @property
    def warmup(self) -> int:
        return max(200, self.quality_window + self.setup_window)


@dataclass
class SMCProposal:
    """The full, explainable output for one bar. Never an order: the risk engine decides."""

    decision: str = Decision.NO_TRADE.value
    direction: str | None = None
    timeframe: str = ""
    htf_timeframe: str = ""
    setup_type: str | None = None
    structure_state: dict[str, Any] = field(default_factory=dict)
    liquidity_event: dict[str, Any] | None = None
    order_block: dict[str, Any] | None = None
    fair_value_gap: dict[str, Any] | None = None
    entry_zone: tuple[float, float] | None = None
    entry: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    planned_rr: float | None = None
    target_kind: str | None = None
    invalidation: list[str] = field(default_factory=list)
    reason_codes: list[str] = field(default_factory=list)
    data_time: str | None = None
    strategy: str = STRATEGY_ID
    version: str = VERSION
    confidence: str = "none"
    confidence_note: str = "descriptive only: how many optional confluences are present, not a chance of profit"
    advice_only: bool = True

    def as_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


def _gaps(index: pd.DatetimeIndex, seconds: int) -> np.ndarray:
    """True on a bar that follows a missing candle. The weekly close (Friday evening to Sunday evening UTC) and
    the daily one-hour maintenance break are not gaps."""
    d = index.to_series().diff().dt.total_seconds().to_numpy()
    prev = index.to_series().shift(1)
    prev_dow = prev.dt.dayofweek.to_numpy()
    cur_dow = index.dayofweek.to_numpy()
    spans_weekend = (prev_dow == 4) & np.isin(cur_dow, [6, 0])
    allowed = seconds + 3600                     # one missing hour = the daily break
    return np.nan_to_num(d, nan=seconds) > np.where(spans_weekend, 4 * 86400, allowed)


def analyze(df: pd.DataFrame, htf: pd.DataFrame, g: Granularity, htf_g: Granularity,
            p: SMCParams = SMCParams(), blackout: NewsBlackout | None = None,
            detail_for: str = "trades") -> tuple[pd.DataFrame, list[SMCProposal]]:
    """Runs over every bar of df (setup timeframe) and returns the per-bar decisions (the backtester's input:
    decision, entry, stop, target, atr, reasons) plus the full proposal for each bar listed by `detail_for`
    ("trades": every candidate bar, "last": only the newest bar, "all": every bar)."""
    n = len(df)
    a = atr(df, p.atr_n)
    av = a.to_numpy(float)
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    vol_rank = percentile_rank(a / df["close"], 500).to_numpy(float)
    internal = smc.structure(df, a, p.internal_left, p.internal_right, p.bos_buffer_atr)
    external = smc.structure(df, a, p.external_left, p.external_right, p.bos_buffer_atr)
    pools = smc.liquidity_pools(df, a, p.internal_left, p.internal_right, p.eq_tol_atr)
    sw = smc.sweeps(df, a, [smc.Pool(x.side, x.price, x.known_at, x.equal, touches=list(x.touches)) for x in pools],
                    p.max_sweep_pen_atr)
    disp = smc.displacement(df, a, p.disp_body_atr, p.disp_body_ratio)
    zones = sorted(smc.fair_value_gaps(df, a, p.min_fvg_atr) + smc.order_blocks(df, disp, internal, p.ob_max_leg),
                   key=lambda z: z.created)
    if len(htf):
        ha = atr(htf, p.atr_n)
        hst = smc.structure(htf, ha, p.htf_left, p.htf_right, p.bos_buffer_atr)
        bias = smc.align_closed(htf, smc.htf_bias(hst, p.htf_min_bars), htf_g.seconds, df.index, g.seconds)
    else:
        bias = np.array(["uncertain"] * n, dtype=object)
    session_ok = smc.in_sessions(df.index, p.sessions)
    gap = _gaps(df.index, g.seconds)
    gap_recent = pd.Series(gap.astype(int)).rolling(p.quality_window, min_periods=1).max().to_numpy() > 0
    bar_close = df.index + pd.Timedelta(seconds=g.seconds)

    rows: list[tuple[Any, ...]] = []
    props: list[SMCProposal] = []
    live: list[smc.Zone] = []
    zk = 0
    for t in range(n):
        while zk < len(zones) and zones[zk].created <= t:
            live.append(zones[zk])
            zk += 1
        for z in live:
            z.update(h[t], lo[t], c[t], t)
        live = [z for z in live if z.state not in ("filled", "invalidated") or z.touched_at == t]
        prop = SMCProposal(timeframe=g.value, htf_timeframe=htf_g.value, data_time=bar_close[t].isoformat())
        codes = prop.reason_codes
        b = str(bias[t])
        prop.structure_state = {"htf_bias": b, "internal_trend": int(internal.trend[t]),
                                "external_trend": int(external.trend[t])}
        if t < p.warmup or not np.isfinite(av[t]):
            codes.append("WARMUP")
        elif gap_recent[t]:
            codes.append("DATA_GAP")
        elif b not in ("bullish", "bearish"):
            codes.append(f"BIAS_{b.upper()}")
        elif np.isfinite(vol_rank[t]) and vol_rank[t] > p.max_vol_pct:
            codes.append("ABNORMAL_VOLATILITY")
        elif not session_ok[t]:
            codes.append("OUTSIDE_SESSION")
        elif blackout is not None and blackout.active(bar_close[t].to_pydatetime()) is not None:
            codes.append("NEWS_BLACKOUT")
        else:
            _setup(t, UP if b == "bullish" else DOWN, prop, p, df, av, internal, external, pools, sw, live, disp)
        trade = prop.decision != Decision.NO_TRADE.value
        rows.append((prop.decision, prop.entry if trade else np.nan, prop.stop_loss if trade else np.nan,
                     prop.take_profit if trade else np.nan, av[t], ";".join(codes)))
        if detail_for == "all" or (detail_for == "trades" and trade) or (detail_for == "last" and t == n - 1):
            props.append(prop)
    out = pd.DataFrame(rows, index=df.index, columns=["decision", "entry", "stop", "target", "atr", "reasons"])
    return out, props


def _setup(t: int, side: int, prop: SMCProposal, p: SMCParams, df: pd.DataFrame, av: np.ndarray,
           internal: smc.Structure, external: smc.Structure, pools: list[smc.Pool], sw: list[smc.Sweep],
           live: list[smc.Zone], disp: np.ndarray) -> None:
    o, lo, h, c = (df[k].to_numpy(float) for k in ("open", "low", "high", "close"))
    codes = prop.reason_codes
    want_sweep = DOWN if side == UP else UP           # longs need sell-side liquidity taken first
    sweep = next((s for s in reversed(sw) if s.side == want_sweep and t - p.setup_window <= s.bar <= t), None)
    if sweep is None:
        codes.append("NO_LIQUIDITY_SWEEP")
        return
    prop.liquidity_event = {"type": "sell-side sweep" if side == UP else "buy-side sweep", "bar_time":
                            df.index[sweep.bar].isoformat(), "level": sweep.level, "extreme": sweep.extreme,
                            "equal_levels": sweep.equal}
    ev = [(i, int(internal.event[i])) for i in range(sweep.bar, t + 1) if np.sign(internal.event[i]) == side]
    if not ev:
        codes.append("NO_STRUCTURE_BREAK")
        return
    b, kind = ev[-1]
    if any(internal.choch_invalidated[b + 1:t + 1]):
        codes.append("CHOCH_INVALIDATED")
        return
    setup_type = ("CHoCH" if abs(kind) == 2 else "BOS")
    zones = [z for z in live if z.side == side and sweep.bar <= z.created <= t and z.touched_at == t
             and z.state in ("partial", "filled")]
    if not zones:
        codes.append("NO_ZONE_RETEST")
        return
    z = max(zones, key=lambda q: (q.kind == "OB", q.created))
    confirm = (c[t] > o[t] and c[t] > z.bottom) if side == UP else (c[t] < o[t] and c[t] < z.top)
    if not confirm:
        codes.append("NO_CONFIRMATION_CANDLE")
        return
    a = av[t]
    entry = float(c[t])
    tol = p.entry_tol_atr * a
    if (side == UP and entry > z.top + tol) or (side == DOWN and entry < z.bottom - tol):
        codes.append("ENTRY_OUTSIDE_ZONE")
        return
    rng = smc.dealing_range(external, t, h, lo)
    where = smc.zone_of(entry, rng)
    prop.structure_state.update({"dealing_range": rng, "price_zone": where, "break": setup_type,
                                 "break_time": df.index[b].isoformat()})
    if p.require_discount and where != ("discount" if side == UP else "premium"):
        codes.append("NOT_IN_DISCOUNT" if side == UP else "NOT_IN_PREMIUM")
        return
    stop = sweep.extreme - side * p.stop_buffer_atr * a
    risk = side * (entry - stop)
    if risk <= 0:
        codes.append("STOP_ON_WRONG_SIDE")
        return
    targets = smc.open_pools(pools, t, side, entry, df)
    tgt = next((x for x in targets if side * (x - entry) / risk >= p.min_rr), None)
    kind_t = "liquidity"
    if tgt is None:
        if not p.allow_rr_fallback:
            codes.append("NO_LIQUIDITY_TARGET")
            return
        tgt, kind_t = entry + side * p.fallback_rr * risk, "reward_target"
    rr = side * (tgt - entry) / risk
    if rr < p.min_rr:
        codes.append("REWARD_RISK_TOO_LOW")
        return
    other = [q for q in zones if q is not z]
    prop.decision = Decision.BUY.value if side == UP else Decision.SELL.value
    prop.direction = "long" if side == UP else "short"
    prop.setup_type = f"sweep + {setup_type} + {z.kind} retest"
    prop.entry_zone = (z.bottom, z.top)
    prop.entry, prop.stop_loss, prop.take_profit = entry, round(float(stop), 2), round(float(tgt), 2)
    prop.planned_rr, prop.target_kind = round(float(rr), 2), kind_t
    info = {"bottom": z.bottom, "top": z.top, "formed": df.index[z.source_bar].isoformat(), "state": z.state}
    if z.kind == "OB":
        prop.order_block = info
        fvg = next((q for q in other if q.kind == "FVG"), None)
        if fvg:
            prop.fair_value_gap = {"bottom": fvg.bottom, "top": fvg.top,
                                   "formed": df.index[fvg.source_bar].isoformat(), "state": fvg.state}
    else:
        prop.fair_value_gap = info
    prop.invalidation = [f"a close {'below' if side == UP else 'above'} {prop.stop_loss:,.2f} (beyond the swept "
                         "liquidity)", f"the higher-timeframe bias turns {'bearish' if side == UP else 'bullish'} "
                         "or uncertain before entry", "a news blackout or a failed risk check at entry time"]
    codes.append("SETUP_COMPLETE")
    extras = sum([sweep.equal, len(other) > 0, setup_type == "CHoCH", kind_t == "liquidity",
                  bool(disp[max(sweep.bar, b - 3):t + 1].astype(bool).any())])
    prop.confidence = "high" if extras >= 4 else "medium" if extras >= 2 else "low"


def latest(df: pd.DataFrame, htf: pd.DataFrame, g: Granularity, htf_g: Granularity, p: SMCParams = SMCParams(),
           blackout: NewsBlackout | None = None, now: datetime | None = None) -> SMCProposal:
    """The proposal for the newest CLOSED bar in df (the dashboard's SMC view). Advice only."""
    if len(df) < p.warmup:
        prop = SMCProposal(timeframe=g.value, htf_timeframe=htf_g.value)
        prop.reason_codes.append(f"NOT_ENOUGH_DATA ({len(df)} of {p.warmup} candles)")
        return prop
    _, props = analyze(df, htf, g, htf_g, p, blackout, detail_for="last")
    return props[-1]
