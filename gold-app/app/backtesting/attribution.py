"""Signal-rejection attribution: for every historical candle, why each strategy version did NOT trade.

For each candle we record the FIRST rule that failed (the order the strategy checks them) and ALL rules that fail,
in one fixed vocabulary (REASONS below). A "candidate setup" is a candle where the strategy's own starting event
happened (SMC: a liquidity sweep inside the setup window; EMA: a fast/slow cross; breakout: a close outside the
channel; mean reversion: a close outside the band). Signals the rules approved but the backtester could not take are
"duplicate_signal" (a position was already open) or "risk_limit" (daily trade cap, losing-streak pause, size or stop
limits).

Missing or broken data is NEVER counted as an ordinary "no setup": it has its own reasons (missing_data, stale_data,
insufficient_history), so a quiet strategy and a blind one look different.

Same candles, costs, risk limits and news rule as app/backtesting/compare.py. Nothing here places an order.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.backtesting.compare import _run, htf_for
from app.backtesting.engine import Costs
from app.domain.enums import Decision, Granularity, Regime
from app.indicators.support_resistance import donchian
from app.indicators.technical import ema, rsi, sma
from app.indicators.volatility import atr
from app.risk.limits import Instrument, RiskLimits
from app.risk.news_blackout import NewsBlackout
from app.settings import ROOT
from app.strategy import catalog, gold_breakout, ideas_v2, ideas_v3
from app.strategy.catalog import StrategySpec
from app.strategy.regime import regimes
from app.strategy.smc import concepts as smc_concepts
from app.strategy.smc import strategy as smc_strategy

OUT_DIR = ROOT / "data" / "attribution"

REASONS = (
    "insufficient_history", "htf_bias_missing", "htf_bias_uncertain", "protected_swing_missing",
    "liquidity_pool_missing", "liquidity_sweep_missing", "bos_missing", "choch_missing", "displacement_missing",
    "order_block_missing", "fair_value_gap_missing", "retest_missing", "entry_zone_invalid", "stop_invalid",
    "reward_target_invalid", "risk_reward_too_low", "spread_too_wide", "volatility_invalid", "news_blackout",
    "session_filter", "stale_data", "missing_data", "duplicate_signal", "risk_limit", "unknown_error",
)
DATA_REASONS = ("missing_data", "stale_data", "insufficient_history")

# How the simpler strategies' rules map onto the shared vocabulary (shown on the dashboard and in the export).
MAPPING_NOTES = {
    "ema_trend": "no fast/slow EMA cross -> bos_missing (entry trigger); cross against the 200 EMA -> "
                 "htf_bias_uncertain (trend filter)",
    "ema_atr_benchmark_v1": "as ema_trend, plus outside London/New York -> session_filter",
    "vol_breakout": "no close outside the channel -> bos_missing; regime not trending the same way -> "
                    "htf_bias_uncertain; top-volatility filter -> volatility_invalid",
    "mean_reversion": "regime not RANGE -> htf_bias_uncertain; close not beyond the band -> entry_zone_invalid; "
                      "RSI not confirming -> retest_missing",
    "smc_strict_v1": "native SMC reason codes (docs/smc.md), translated one to one",
    "smc_balanced_v1": "native SMC reason codes (docs/smc.md), translated one to one",
}


def _data_flags(df: pd.DataFrame, g: Granularity, window: int = 48) -> np.ndarray:
    """True for candles within `window` bars after a missing candle (weekend and daily break excluded)."""
    gap = smc_strategy._gaps(pd.DatetimeIndex(df.index), g.seconds)
    return np.asarray(pd.Series(gap.astype(int)).rolling(window, min_periods=1).max().to_numpy() > 0)


def _news(df: pd.DataFrame, g: Granularity, blackout: NewsBlackout | None) -> np.ndarray:
    if blackout is None:
        return np.zeros(len(df), dtype=bool)
    close_t = df.index + pd.Timedelta(seconds=g.seconds)
    return np.array([blackout.active(t.to_pydatetime()) is not None for t in close_t])


def _join(*parts: tuple[str, Any]) -> list[str]:
    return [name for name, failed in parts if bool(failed)]


def bar_reasons(spec: StrategySpec, df: pd.DataFrame, g: Granularity, params: Any,
                blackout: NewsBlackout | None, bias: tuple[pd.DataFrame, Granularity] | None = None) -> pd.DataFrame:
    """One row per candle: decision (after the news rule), first_reason, all_reasons (';'-joined), candidate."""
    n = len(df)
    news = _news(df, g, blackout)
    if spec.id in (smc_strategy.STRATEGY_ID, smc_strategy.BALANCED_ID):
        htf, hg = bias if bias is not None else htf_for(df, g)
        dec, _ = smc_strategy.analyze(df, htf, g, hg, params, blackout, detail_for="none", attribution=True,
                                      strategy_id=spec.id)
        gates = {"WARMUP", "DATA_GAP", "BIAS_UNCERTAIN", "BIAS_RANGING", "ABNORMAL_VOLATILITY", "OUTSIDE_SESSION",
                 "NEWS_BLACKOUT"}
        first = []
        for r, every in zip(dec["reasons"], dec["all_reasons"], strict=True):
            code = str(r).split(";")[0] if r else ""
            # a gate's precise name (e.g. htf_bias_missing vs uncertain) comes from the attribution list
            first.append((str(every).split(";")[0] if code in gates and every else
                          smc_strategy.ATTRIBUTION.get(code, "unknown_error")) if code else "")
        out = pd.DataFrame({"decision": dec["decision"], "first_reason": first, "all_reasons": dec["all_reasons"],
                            "candidate": dec["sweep"].astype(bool)}, index=df.index)
        return _finish(out, df)
    c = df["close"]
    rows: list[list[str]] = []
    if spec.id in ("ema_trend", "ema_atr_benchmark_v1"):
        p = params
        f, s, tr, a = ema(c, p.fast), ema(c, p.slow), ema(c, p.trend), atr(df)
        up = ((f > s) & (f.shift(1) <= s.shift(1))).to_numpy()
        dn = ((f < s) & (f.shift(1) >= s.shift(1))).to_numpy()
        trend_ok = (up & (c > tr).to_numpy()) | (dn & (c < tr).to_numpy())
        sess = (smc_concepts.in_sessions(pd.DatetimeIndex(df.index), p.sessions)
                if spec.id == "ema_atr_benchmark_v1" and g is not Granularity.D else np.ones(n, dtype=bool))
        warm = (np.arange(n) < p.warmup) | a.isna().to_numpy()
        cand = up | dn
        for i in range(n):
            rows.append(_join(("insufficient_history", warm[i]), ("bos_missing", not cand[i]),
                              ("htf_bias_uncertain", cand[i] and not trend_ok[i]),
                              ("session_filter", not sess[i]), ("news_blackout", news[i])))
    elif spec.id == "vol_breakout":
        p = params
        sig = gold_breakout.signals(df, p)
        ch = donchian(df, p.channel)
        above, below = (c > ch["upper"]).to_numpy(), (c < ch["lower"]).to_numpy()
        reg = sig["regime"].to_numpy()
        warm = (np.arange(n) < p.warmup) | sig["atr"].isna().to_numpy()
        cand = above | below
        for i in range(n):
            right = (above[i] and reg[i] == Regime.TREND_UP.value) or (below[i] and reg[i] == Regime.TREND_DOWN.value)
            rows.append(_join(("insufficient_history", warm[i]), ("bos_missing", not cand[i]),
                              ("volatility_invalid", cand[i] and reg[i] == Regime.VOLATILE.value),
                              ("htf_bias_uncertain", cand[i] and not right and reg[i] != Regime.VOLATILE.value),
                              ("news_blackout", news[i])))
    elif spec.id == "mean_reversion":
        p = params
        m, sd, r = sma(c, p.n), c.rolling(p.n).std(), rsi(c, p.rsi_n)
        lo_b, hi_b = (c < m - p.bands * sd).to_numpy(), (c > m + p.bands * sd).to_numpy()
        rng = (regimes(df) == Regime.RANGE.value).to_numpy()
        rsi_ok = (lo_b & (r < p.rsi_low).to_numpy()) | (hi_b & (r > 100 - p.rsi_low).to_numpy())
        warm = (np.arange(n) < p.warmup) | atr(df).isna().to_numpy()
        cand = lo_b | hi_b
        for i in range(n):
            rows.append(_join(("insufficient_history", warm[i]), ("htf_bias_uncertain", not rng[i]),
                              ("entry_zone_invalid", not cand[i]), ("retest_missing", cand[i] and not rsi_ok[i]),
                              ("news_blackout", news[i])))
    # rounds two and three: one combined entry rule each, so "no setup" or a gate
    elif spec.id in ideas_v2.IDEAS or spec.id in ideas_v3.IDEAS:
        raw = spec.decide(df, df, g, g, params, None)["decision"].to_numpy()
        warm = (np.arange(n) < params.warmup) | atr(df).isna().to_numpy()
        cand = raw != Decision.NO_TRADE.value
        for i in range(n):
            rows.append(_join(("insufficient_history", warm[i]), ("bos_missing", not cand[i]),
                              ("news_blackout", news[i])))
    else:
        raise KeyError(f"no attribution rules for {spec.id}")
    b_df, b_g = bias if bias is not None else htf_for(df, g)
    dec = spec.decide(df, b_df, g, b_g, params, None)["decision"].to_numpy().copy()
    dec[news] = Decision.NO_TRADE.value
    out = pd.DataFrame({"decision": dec, "first_reason": [x[0] if x else "" for x in rows],
                        "all_reasons": [";".join(x) for x in rows], "candidate": cand}, index=df.index)
    return _finish(out, df)


def _finish(out: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """A traded bar has no rejection reason; a no-trade bar always has one (unknown_error if none was found)."""
    trade = out["decision"] != Decision.NO_TRADE.value
    out.loc[trade, ["first_reason", "all_reasons"]] = ""
    blank = ~trade & (out["first_reason"] == "")
    out.loc[blank, ["first_reason", "all_reasons"]] = "unknown_error"
    out["candidate"] = out["candidate"] | trade
    return out


def _counts(series: pd.Series, total: int) -> dict[str, dict[str, float | int]]:
    counts = {k: 0 for k in REASONS}
    for v in series:
        for code in str(v).split(";"):
            if code:
                counts[code] = counts.get(code, 0) + 1
    return {k: {"count": v, "pct": round(100 * v / total, 2) if total else 0.0} for k, v in counts.items()}


def report_one(spec: StrategySpec, df: pd.DataFrame, g: Granularity, limits: RiskLimits, instrument: Instrument,
               costs: Costs = Costs(), blackout: NewsBlackout | None = None, balance: float = 10_000.0,
               params: Any = None, bias: tuple[pd.DataFrame, Granularity] | None = None) -> dict[str, Any]:
    params = params if params is not None else spec.params
    base = {"id": spec.id, "version": spec.version, "granularity": g.value, "mapping": MAPPING_NOTES.get(spec.id, ""),
            "period": [str(df.index[0]), str(df.index[-1])] if len(df) else None}
    try:
        bars = bar_reasons(spec, df, g, params, blackout, bias)
        r = _run(spec, df, g, params, limits, instrument, costs, blackout, None, balance, bias)
    except Exception as exc:  # recorded, never hidden: the report says the strategy could not be measured
        return {**base, "error": f"{type(exc).__name__}: {exc}"[:300], "candles_evaluated": len(df),
                "first_reason_all_candles": _counts(pd.Series(["unknown_error"] * len(df)), len(df))}
    trades = r.trades
    signals = bars.index[bars["decision"] != Decision.NO_TRADE.value]
    taken = set(pd.DatetimeIndex(trades["signal_time"])) if len(trades) else set()
    # approved by the rules but not taken by the backtester: a position was open, or a risk limit refused it
    spans = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in zip(trades.get("entry_time", []),
                                                                  trades.get("exit_time", []), strict=False)]
    for t in signals:
        if t in taken or t == df.index[-1]:          # the last candle has no next open to fill at
            continue
        busy = any(a <= t < b for a, b in spans)
        code = "duplicate_signal" if busy else "risk_limit"
        bars.loc[t, ["first_reason", "all_reasons"]] = code
    cand = bars[bars["candidate"]]
    approved = int(sum(1 for t in signals if t in taken))
    pending = int(df.index[-1] in set(signals) and df.index[-1] not in taken)   # newest candle: fills next open
    rejected_cand = cand[cand["first_reason"] != ""]
    rejected_all = bars[bars["first_reason"] != ""]
    span_days = max((df.index[-1] - df.index[0]).total_seconds() / 86400, 1e-9) if len(df) else 0.0
    tt = pd.DatetimeIndex(sorted(taken))
    gaps_days = np.diff(tt.asi8) / 86400e9 if len(tt) > 1 else np.array([])
    sig_gaps = np.diff(pd.DatetimeIndex(signals).asi8) / 86400e9 if len(signals) > 1 else np.array([])
    data_bars = int(bars["first_reason"].isin(DATA_REASONS).sum())
    gap_flag = _data_flags(df, g)
    months = pd.DatetimeIndex(tt).tz_convert("UTC").strftime("%Y-%m") if len(tt) else []
    per_month = pd.Series(1, index=months).groupby(level=0).sum() if len(tt) else pd.Series(dtype=int)
    return {
        **base,
        "candles_evaluated": len(df),
        "candidate_setups": len(cand),
        "rejected": len(rejected_cand),
        "approved": approved,
        "pending_on_newest_candle": pending,
        "signals_from_rules": len(signals),
        "first_reason_all_candles": _counts(rejected_all["first_reason"], len(rejected_all)),
        "first_reason_candidates": _counts(rejected_cand["first_reason"], len(rejected_cand)),
        "all_reasons_candidates": _counts(rejected_cand["all_reasons"], len(rejected_cand)),
        "data_problem_candles": data_bars,
        "candles_near_a_data_gap": int(gap_flag.sum()),
        "signals_near_a_data_gap": int(sum(gap_flag[df.index.get_loc(t)] for t in signals)),
        "trades_per_month": round(approved / (span_days / 30.4375), 3) if span_days else 0.0,
        "trades_per_year": round(approved / (span_days / 365.25), 2) if span_days else 0.0,
        "busiest_month": {str(per_month.idxmax()): int(per_month.max())} if len(per_month) else {},
        "avg_days_between_trades": round(float(gaps_days.mean()), 2) if len(gaps_days) else None,
        "avg_days_between_signals": round(float(sig_gaps.mean()), 2) if len(sig_gaps) else None,
    }


def run(df: pd.DataFrame, g: Granularity, limits: RiskLimits, instrument: Instrument, costs: Costs = Costs(),
        blackout: NewsBlackout | None = None, ids: tuple[str, ...] | None = None, source: str = "") -> dict[str, Any]:
    specs = [s for s in catalog.all_strategies() if ids is None or s.id in ids]
    if g is Granularity.D:          # SMC needs a higher timeframe above the setup candles; there is none above daily
        specs = [s for s in specs if not s.id.startswith("smc_")]
    return {"created": datetime.now(UTC).isoformat(), "granularity": g.value, "candles": len(df), "source": source,
            "costs": {"spread_usd": costs.spread_usd, "slippage_usd": costs.slippage_usd},
            "reasons": list(REASONS), "strategies": [report_one(s, df, g, limits, instrument, costs, blackout)
                                                     for s in specs],
            "note": "Why each strategy did not trade, candle by candle. Data problems are counted separately from "
                    "'no setup'. Past data only."}


# --- export -----------------------------------------------------------------------------------------------------------
def to_csv(report: dict[str, Any]) -> str:
    """One row per strategy x reason: counts over all rejected candles and over candidate setups."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["strategy", "version", "granularity", "candles_evaluated", "candidate_setups", "rejected", "approved",
                "trades_per_month", "trades_per_year", "avg_days_between_signals", "reason",
                "first_reason_all_candles", "first_reason_all_candles_pct", "first_reason_candidates",
                "first_reason_candidates_pct", "any_reason_candidates", "any_reason_candidates_pct"])
    for s in report.get("strategies", []):
        fa, fc, ac = (s.get(k) or {} for k in ("first_reason_all_candles", "first_reason_candidates",
                                                "all_reasons_candidates"))
        for code in REASONS:
            w.writerow([s["id"], s["version"], s["granularity"], s.get("candles_evaluated"),
                        s.get("candidate_setups"), s.get("rejected"), s.get("approved"), s.get("trades_per_month"),
                        s.get("trades_per_year"), s.get("avg_days_between_signals"), code,
                        (fa.get(code) or {}).get("count", 0), (fa.get(code) or {}).get("pct", 0),
                        (fc.get(code) or {}).get("count", 0), (fc.get(code) or {}).get("pct", 0),
                        (ac.get(code) or {}).get("count", 0), (ac.get(code) or {}).get("pct", 0)])
    return buf.getvalue()


def save(report: dict[str, Any], folder: Path = OUT_DIR) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"attribution-{report['granularity']}"
    j, c = folder / f"{stem}.json", folder / f"{stem}.csv"
    j.write_text(json.dumps(report, indent=1, default=str))
    c.write_text(to_csv(report))
    return j, c


def latest(folder: Path = OUT_DIR) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in sorted(folder.glob("attribution-*.json")):
        try:
            out[p.stem.split("-", 1)[1]] = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
    return out
