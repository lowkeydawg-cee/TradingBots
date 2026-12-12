"""Controlled multi-timeframe experiment on ONE five-minute XAU/USD dataset.

What is held identical for every run (config/experiment.yaml): the five-minute data and its provider, the dates,
the training / validation / out-of-sample cut times, starting balance, risk limits (config/risk.yaml), spread,
slippage, commission, financing, the news-blackout rule and each strategy's own session rule.

Two modes, reported in separate sections and never ranked together:
- standalone: each strategy on one timeframe only (SMC takes its bias from that same timeframe);
- top-down: the bias comes from a higher timeframe, the setup from a lower one, optionally with the entry timed on
  five-minute candles.

Look-ahead protection: only closed candles are used (aggregation.py), a higher-timeframe value reaches a lower-
timeframe bar only after the higher candle has CLOSED (smc.concepts.align_closed), swing detection is confirmed only
`right` bars later (smc.concepts), fills happen on the next candle's open, and news windows are fixed recurring
times known in advance. `lookahead_check` re-runs every combination on the five-minute data cut short and demands
identical decisions.

Evidence (stage 1 of the scientific-testing plan): every combination is run under three cost scenarios
(optimistic / central / stressed costs, plus an entry-delay run that acts one candle late on fast timeframes; costs
and timing are stressed SEPARATELY so higher costs can never look like an improvement) and before costs; trades
touching stop and target in one candle are flagged; bootstrap and trade-order ranges are reported; one evidence
gate (evidence_gate.py) labels every row; the holdout stays SEALED until the design is frozen
(registry.py); every run is recorded with code, data and design hashes.

Nothing here is a forecast or a promise of profit. A sample-size label is an evidence level, not proof.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from app.backtesting import costs_model, evidence_gate, registry, uncertainty
from app.backtesting.aggregation import Aggregated, aggregate, base_missing_events
from app.backtesting.anti_leakage import LeakageError, assert_fills_after_signals
from app.backtesting.compare import measure
from app.backtesting.engine import BacktestResult, Costs, run_backtest
from app.domain.enums import Decision, Granularity
from app.indicators.technical import ema
from app.risk.limits import Instrument, RiskLimits
from app.risk.news_blackout import NewsBlackout
from app.settings import ROOT
from app.strategy import catalog
from app.strategy.catalog import COLUMNS, StrategySpec
from app.strategy.smc.concepts import session_of

CONFIG = ROOT / "config" / "experiment.yaml"
OUT_DIR = ROOT / "data" / "experiment"
STANDALONE, TOP_DOWN = "standalone", "top_down"


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text()))


def costs_from(cfg: dict[str, Any]) -> Costs:
    c = cfg["costs"]
    return Costs(float(c["spread_usd"]), float(c["slippage_usd"]), float(c.get("commission_usd", 0.0)),
                 float(c.get("financing_usd_per_day", 0.0)))


def sample_label(trades: int, cfg: dict[str, Any] | None = None) -> str:
    for row in (cfg or load_config())["sample_size"]:
        if row["below"] is None or trades < row["below"]:
            return str(row["label"])
    return "stronger evidence"


SAMPLE_RANK = {"exploratory": 0, "preliminary": 1, "meaningful": 2, "stronger evidence": 3}


@dataclass(frozen=True)
class Cuts:
    validation: pd.Timestamp
    out_of_sample: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp

    def as_dict(self) -> dict[str, str]:
        return {"start": str(self.start), "validation_from": str(self.validation),
                "out_of_sample_from": str(self.out_of_sample), "end": str(self.end)}


def cuts_for(m5: pd.DataFrame, cfg: dict[str, Any]) -> Cuts:
    """Cut times taken from the five-minute data, so every timeframe is split on the same dates."""
    pin = cfg["splits"].get("pinned")
    if pin:     # the exact cut dates of an earlier run, so a holdout check uses the holdout that run left unseen
        return Cuts(pd.Timestamp(pin["validation_from"]), pd.Timestamp(pin["out_of_sample_from"]), m5.index[0],
                    m5.index[-1])
    n = len(m5)
    a = int(n * cfg["splits"]["training"])
    b = int(n * (cfg["splits"]["training"] + cfg["splits"]["validation"]))
    return Cuts(m5.index[a], m5.index[b], m5.index[0], m5.index[-1])


@dataclass(frozen=True)
class Hold:
    max_hold_bars: int


# --- decisions ---------------------------------------------------------------------------------------------------
def _news(dec: pd.DataFrame, g: Granularity, blackout: NewsBlackout | None) -> pd.DataFrame:
    """The same news rule for everyone: no new signal from a candle that closes inside a blackout window."""
    if blackout is None or dec.empty:
        return dec
    close_t = dec.index + pd.Timedelta(seconds=g.seconds)
    blocked = np.array([blackout.active(t.to_pydatetime()) is not None for t in close_t])
    signal = dec["decision"].isin([Decision.BUY.value, Decision.SELL.value]).to_numpy()
    lost = list(dec.attrs.get("news_blocked_at", [])) + [str(t) for t in dec.index[blocked & signal]]
    dec.loc[blocked, ["decision", "entry"]] = [Decision.NO_TRADE.value, np.nan]
    dec.attrs["news_blocked_at"] = lost         # reported separately: opportunities the news rule removed
    return dec


def _htf_trend_filter(dec: pd.DataFrame, df: pd.DataFrame, g: Granularity, htf: pd.DataFrame,
                      hg: Granularity, n: int = 50) -> pd.DataFrame:
    """Top-down filter for the EMA benchmark: keep a BUY only while the last CLOSED higher-timeframe candle is above
    its 50 EMA (SELL: below). SMC does not need this; it reads its bias from the higher timeframe itself."""
    if htf.empty:
        dec.loc[:, ["decision", "entry"]] = [Decision.NO_TRADE.value, np.nan]
        return dec
    up = (htf["close"] > ema(htf["close"], n)).to_numpy()
    h_close = (htf.index + pd.Timedelta(seconds=hg.seconds)).to_numpy()
    l_close = (df.index + pd.Timedelta(seconds=g.seconds)).to_numpy()
    pos = np.searchsorted(h_close, l_close, side="right") - 1
    known = pos >= n
    bias_up = np.where(known, up[np.clip(pos, 0, None)], False)
    bias_dn = np.where(known, ~up[np.clip(pos, 0, None)], False)
    d = dec["decision"].to_numpy()
    keep = ((d == Decision.BUY.value) & bias_up) | ((d == Decision.SELL.value) & bias_dn)
    drop = np.isin(d, [Decision.BUY.value, Decision.SELL.value]) & ~keep
    dec.loc[drop, ["decision", "entry"]] = [Decision.NO_TRADE.value, np.nan]
    return dec


def decide(spec: StrategySpec, df: pd.DataFrame, g: Granularity, htf: pd.DataFrame | None, hg: Granularity | None,
           blackout: NewsBlackout | None) -> pd.DataFrame:
    """Standalone when htf is None (the strategy sees one timeframe only), top-down otherwise."""
    if htf is None or hg is None:
        dec = spec.decide(df, df, g, g, spec.params, None)[COLUMNS].copy()
    else:
        dec = spec.decide(df, htf, g, hg, spec.params, None)[COLUMNS].copy()
        if not spec.id.startswith("smc_"):
            dec = _htf_trend_filter(dec, df, g, htf, hg)
    return _news(dec, g, blackout)


def entry_on_m5(setup: pd.DataFrame, sg: Granularity, m5: pd.DataFrame) -> pd.DataFrame:
    """Five-minute entry timing for a setup found on a slower timeframe. After a setup candle CLOSES, the first
    five-minute candle inside the next setup-length window that closes in the trade's direction (close above open for
    a BUY) becomes the signal; the stop and target are the setup's. No confirming candle in that window = no trade."""
    out = pd.DataFrame({"decision": Decision.NO_TRADE.value, "entry": np.nan, "stop": np.nan, "target": np.nan,
                        "atr": np.nan}, index=m5.index)
    idx = m5.index
    o, c = m5["open"].to_numpy(), m5["close"].to_numpy()
    sig = setup[setup["decision"].isin([Decision.BUY.value, Decision.SELL.value])]
    for t, row in sig.iterrows():
        closed_at = t + pd.Timedelta(seconds=sg.seconds)
        a = int(idx.searchsorted(closed_at, side="left"))
        b = int(idx.searchsorted(closed_at + pd.Timedelta(seconds=sg.seconds), side="left"))
        s = 1.0 if row["decision"] == Decision.BUY.value else -1.0
        for i in range(a, b):
            if s * (c[i] - o[i]) > 0:
                out.iloc[i, :] = [row["decision"], c[i], row["stop"], row["target"], row["atr"]]
                break
    return out


# --- one combination ---------------------------------------------------------------------------------------------
def _trim(r: BacktestResult, start: pd.Timestamp) -> BacktestResult:
    if len(r.trades):
        r.trades = r.trades[r.trades["signal_time"] >= start].reset_index(drop=True)
    r.equity = r.equity[r.equity.index >= start]
    return r


def _period(df: pd.DataFrame, dec: pd.DataFrame, g: Granularity, hold: Any, limits: RiskLimits,
            instrument: Instrument, costs: Costs, balance: float, start: pd.Timestamp | None,
            end: pd.Timestamp | None, spreads: np.ndarray | None = None, delay_bars: int = 0) -> BacktestResult:
    part = df if end is None else df[df.index < end]
    d = costs_model.delay(dec.loc[part.index].copy(), delay_bars)
    if start is not None:
        d.loc[d.index < start, ["decision", "entry"]] = [Decision.NO_TRADE.value, np.nan]
    sp = None if spreads is None else spreads[:len(part)]
    r = run_backtest(part, g, limits, instrument, hold, costs, balance, decisions=d, spread_by_bar=sp)
    return _trim(r, start) if start is not None else r


def _extra(r: BacktestResult, m: dict[str, Any], df: pd.DataFrame, g: Granularity, balance: float,
           cfg: dict[str, Any]) -> dict[str, Any]:
    t = r.trades
    n = len(t)
    m["sample_size"] = sample_label(n, cfg)
    if not n:
        m.update({"avg_win_r": None, "avg_loss_r": None, "avg_holding_hours": None, "total_return_after_costs": 0.0,
                  "profitable_months_pct": None, "volatility_regimes_profitable": None, "by_session_all": {}})
        return m
    wins, losses = t[t["pnl"] > 0], t[t["pnl"] <= 0]
    hold = (pd.to_datetime(t["exit_time"]) - pd.to_datetime(t["entry_time"])).dt.total_seconds() / 3600
    months = m.get("by_month") or {}
    vol = {k: v for k, v in (m.get("by_volatility") or {}).items() if k != "unknown"}
    sess: dict[str, dict[str, float | int]] = {}
    for k, grp in t.groupby([session_of(pd.Timestamp(x)) for x in t["signal_time"]]):
        sess[str(k)] = {"trades": len(grp), "pnl": round(float(grp["pnl"].sum()), 2),
                        "avg_r": round(float(grp["r"].mean()), 3)}
    m.update({
        "avg_win_r": round(float(wins["r"].mean()), 3) if len(wins) else None,
        "avg_loss_r": round(float(losses["r"].mean()), 3) if len(losses) else None,
        "avg_holding_hours": round(float(hold.mean()), 2),
        "total_return_after_costs": round(float(t["pnl"].sum()) / balance, 4),
        "profitable_months_pct": round(sum(1 for v in months.values() if v["pnl"] > 0) / len(months), 3)
        if months else None,
        "volatility_regimes_profitable": round(sum(1 for v in vol.values() if v["pnl"] > 0) / len(vol), 3)
        if vol else None,
        "by_session_all": sess,
    })
    m.update(_more(t, months))
    return m


def _more(t: pd.DataFrame, months: dict[str, Any]) -> dict[str, Any]:
    """The rest of the brief's metric list, in R (1R = planned initial risk)."""
    r = t["r"].astype(float)
    n = len(r)
    down = r[r < 0]
    sd = float(r.std(ddof=1)) if n > 1 else 0.0
    dd = float(np.sqrt((np.minimum(r, 0) ** 2).mean())) if n else 0.0
    span_days = max((pd.to_datetime(t["exit_time"]).max() - pd.to_datetime(t["entry_time"]).min()).total_seconds()
                    / 86400, 1.0)
    pos = r[r > 0].sort_values(ascending=False)
    month_pnl = [float(v["pnl"]) for v in months.values()]
    up_months = sum(x for x in month_pnl if x > 0)
    sides = {}
    for side, grp in t.groupby("side"):
        sides[str(side)] = {"trades": len(grp), "expectancy_r": round(float(grp["r"].mean()), 3),
                            "pnl": round(float(grp["pnl"].sum()), 2)}
    return {
        "median_r": round(float(r.median()), 3),
        "downside_deviation_r": round(dd, 3),
        "sharpe_like_per_trade": round(float(r.mean()) / sd, 3) if sd > 0 else None,
        "sortino_like_per_trade": round(float(r.mean()) / dd, 3) if dd > 0 else None,
        "ratio_assumptions": "per trade, in R, no annualisation and no risk-free rate",
        "turnover_trades_per_month": round(n / (span_days / 30.4375), 2),
        "losing_trades": int(len(down)),
        "ambiguous_bar_share": round(float(t["ambiguous"].astype(bool).mean()), 3) if "ambiguous" in t else None,
        "top2_share": round(float(pos.head(2).sum() / pos.sum()), 3) if len(pos) and pos.sum() > 0 else None,
        "best_month_share": round(max(month_pnl) / up_months, 3) if up_months > 0 else None,
        "by_side": sides,
    }


def run_combo(spec: StrategySpec, setup: Aggregated, cuts: Cuts, limits: RiskLimits, instrument: Instrument,
              costs: Costs, balance: float, blackout: NewsBlackout | None, cfg: dict[str, Any],
              bias: Aggregated | None = None, entry_m5: Aggregated | None = None) -> dict[str, Any]:
    g, df = setup.granularity, setup.candles
    mode = STANDALONE if bias is None else TOP_DOWN
    name = g.value if bias is None else f"{bias.granularity.value} bias -> {g.value} setup" + (
        " -> M5 entry" if entry_m5 is not None else "")
    res: dict[str, Any] = {"mode": mode, "strategy": spec.id, "version": spec.version, "combination": name,
                           "timeframe": g.value, "bias_timeframe": bias.granularity.value if bias else None,
                           "entry_timeframe": "M5" if entry_m5 is not None else g.value,
                           "candles": len(df), "warnings": []}
    if len(df) < 50:
        res["warnings"].append(f"only {len(df)} {g.value} candles: nothing to evaluate")
        res.update({"training": {"trades": 0}, "validation": {"trades": 0}, "out_of_sample": {"trades": 0},
                    "sample_size": "exploratory"})
        return res
    dec = decide(spec, df, g, bias.candles if bias else None, bias.granularity if bias else None, blackout)
    run_df, run_g, hold = df, g, spec.params
    if entry_m5 is not None:
        run_df, run_g = entry_m5.candles, Granularity.M5
        lost = list(dec.attrs.get("news_blocked_at", []))
        dec = _news(entry_on_m5(dec, g, run_df), Granularity.M5, blackout)
        dec.attrs["news_blocked_at"] = lost + list(dec.attrs.get("news_blocked_at", []))
        hold = Hold(spec.params.max_hold_bars * (g.seconds // Granularity.M5.seconds))
    sealed = bool((cfg.get("holdout") or {}).get("sealed", True))
    fast = g.value in cfg["sensitive_timeframes"] or (entry_m5 is not None and "M5" in cfg["sensitive_timeframes"])
    central = costs_model.scenario(cfg, "central", fast)
    widen = cfg.get("spread_widening")

    def setup_for(sc: dict[str, Any]) -> tuple[Costs, np.ndarray, int]:
        cs = costs_model.costs_for(costs, sc)
        sp = costs_model.spread_by_bar(pd.DatetimeIndex(run_df.index), cs.spread_usd,
                                       widen if sc.get("widening") else None, blackout)
        bp = cfg["costs"].get("spread_bp")
        if bp:      # other markets: round-trip cost in basis points of each candle's price (spread_usd = 1.0)
            sp = sp * run_df["close"].to_numpy(dtype=float) * float(bp) / 1e4
        return cs, sp, int(sc.get("entry_delay_bars", 0))
    c_costs, c_sp, c_delay = setup_for(central)
    periods = {"training": (None, cuts.validation), "validation": (cuts.validation, cuts.out_of_sample)}
    if not sealed:
        periods["out_of_sample"] = (cuts.out_of_sample, None)
    else:
        res["out_of_sample"] = {"sealed": True, "trades": None,
                                "note": "Locked holdout: not computed until the design is frozen and unsealed."}
    evaluated = "validation" if sealed else "out_of_sample"
    res["evaluated_on"] = evaluated
    for key, (start, end) in periods.items():
        r = _period(run_df, dec, run_g, hold, limits, instrument, c_costs, balance, start, end, c_sp, c_delay)
        part = run_df if end is None else run_df[run_df.index < end]
        m = measure(r, part, run_g, balance, blackout) if len(r.equity) else {"trades": 0}
        res[key] = _extra(r, m, part, run_g, balance, cfg)
        if key != evaluated:
            continue
        assert_fills_after_signals(r.trades)
        scen: dict[str, Any] = {"central": {"trades": len(r.trades), "expectancy_r": res[key].get("expectancy_r"),
                                            "total_pnl": res[key].get("total_pnl"), **_sc_desc(central)}}
        for name in [k for k in cfg["cost_scenarios"] if k != "central"]:
            sc = costs_model.scenario(cfg, name, fast)
            cs, sp, dl = setup_for(sc)
            rs = _period(run_df, dec, run_g, hold, limits, instrument, cs, balance, start, end, sp, dl)
            scen[name] = {**_brief(rs), **_sc_desc(sc)}
        r0 = _period(run_df, dec, run_g, hold, limits, instrument, Costs(0.0, 0.0, 0.0, 0.0), balance, start, end)
        scen["before_costs"] = {**_brief(r0), "spread_mult": 0, "slippage_mult": 0, "entry_delay_bars": 0}
        res["scenarios"] = scen
        if key == "out_of_sample":
            r2 = _period(run_df, dec, run_g, hold, limits, instrument, c_costs.scaled(2.0), balance, start, end,
                         c_sp * 2.0, c_delay)
            res["out_of_sample_double_costs"] = _brief(r2)
        nb, na = scen["before_costs"].get("total_pnl") or 0.0, res[key].get("total_pnl") or 0.0
        res[key]["cost_per_trade_usd"] = round((nb - na) / len(r.trades), 2) if len(r.trades) else None
        res[key]["cost_per_trade_note"] = ("approximate: before-cost and after-cost runs can take slightly "
                                           "different trades")
        res["uncertainty"] = {**uncertainty.bootstrap(r.trades["r"] if len(r.trades) else []),
                              **uncertainty.trade_order(r.trades["r"] if len(r.trades) else [])}
    blocked_at = pd.DatetimeIndex(pd.to_datetime(list(dec.attrs.get("news_blocked_at", [])), utc=True))
    e_start, e_end = periods.get(evaluated, (cuts.validation, cuts.out_of_sample))
    in_eval = (blocked_at >= pd.Timestamp(e_start)) if e_start is not None else np.ones(len(blocked_at), bool)
    if e_end is not None:
        in_eval = in_eval & (blocked_at < pd.Timestamp(e_end))
    res["news_blocked_signals"] = {"all_periods": len(blocked_at), "evaluated_period": int(np.sum(in_eval)),
                                   "note": "signals the news rule removed; counted separately, never traded"}
    ev_n = int(res[evaluated].get("trades") or 0)
    res["sample_size"] = sample_label(ev_n, cfg)
    if res["sample_size"] == "exploratory":
        res["warnings"].append(f"insufficient sample: {ev_n} evaluated trades on the {evaluated.replace('_', '-')} "
                               "period (exploratory; under 30)")
    if fast:
        res["warnings"].append(cfg["sensitive_warning"])
    return res


def _brief(r: BacktestResult) -> dict[str, Any]:
    t = r.trades
    return {"trades": len(t), "expectancy_r": round(float(t["r"].mean()), 3) if len(t) else None,
            "total_pnl": round(float(t["pnl"].sum()), 2) if len(t) else 0.0}


def _sc_desc(sc: dict[str, Any]) -> dict[str, Any]:
    return {k: sc.get(k) for k in ("spread_mult", "slippage_mult", "entry_delay_bars", "widening")}


# --- data quality per combination ---------------------------------------------------------------------------------
def data_events(m5: pd.DataFrame, aggs: dict[Granularity, Aggregated],
                base_g: Granularity = Granularity.M5) -> dict[str, Any]:
    from app.market_data.quality_service import open_hours_between
    missing = base_missing_events(m5, base_g)
    idx = pd.DatetimeIndex(m5.index)
    stale = []
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        hours = open_hours_between((a + pd.Timedelta(seconds=base_g.seconds)).to_pydatetime(), b.to_pydatetime())
        if hours >= max(0.5, 2 * base_g.seconds / 3600):   # M5: the stale threshold in config/data_quality.yaml
            stale.append({"after": str(a), "before": str(b), "open_hours": round(hours, 2)})
    expected = len(m5) + len(missing)
    months = round((idx[-1] - idx[0]).total_seconds() / 86400 / 30.4375, 1) if len(idx) > 1 else 0.0
    miss_t = pd.DatetimeIndex(pd.to_datetime(missing)) if missing else pd.DatetimeIndex([], tz="UTC")
    have_m = pd.Series(1, index=idx.strftime("%Y-%m")).groupby(level=0).sum()
    miss_m = (pd.Series(1, index=miss_t.strftime("%Y-%m")).groupby(level=0).sum() if len(miss_t)
              else pd.Series(dtype=int))
    by_month = {k: round(float(have_m.get(k, 0)) / float(have_m.get(k, 0) + miss_m.get(k, 0)), 4)
                for k in sorted(set(have_m.index) | set(miss_m.index))}
    sess_have = pd.Series([session_of(t) for t in idx]).value_counts()
    sess_miss = pd.Series([session_of(t) for t in miss_t]).value_counts() if len(miss_t) else pd.Series(dtype=int)
    by_session = {str(k): round(float(sess_have.get(k, 0)) / float(sess_have.get(k, 0) + sess_miss.get(k, 0)), 4)
                  for k in sorted(set(sess_have.index) | set(sess_miss.index))}
    return {"m5_candles": len(m5), "missing_m5_candles": len(missing),
            "missing_share": round(len(missing) / expected, 4) if expected else None,
            "coverage": round(len(m5) / expected, 4) if expected else None,
            "calendar_months": months, "first_candle": str(idx[0]) if len(idx) else None,
            "last_candle": str(idx[-1]) if len(idx) else None,
            "coverage_by_month": by_month, "coverage_by_session": by_session,
            "stale_events": len(stale), "stale_examples": stale[:10],
            "incomplete_buckets_dropped": {g.value: a.incomplete_dropped for g, a in aggs.items()},
            "note": "Missing or stale data is a data problem, never counted as a NO_TRADE decision."}


# --- rejection waterfall ------------------------------------------------------------------------------------------
CATEGORY = {"missing_data": "DATA_UNAVAILABLE", "insufficient_history": "DATA_UNAVAILABLE",
            "provider_error": "DATA_UNAVAILABLE", "stale_data": "DATA_STALE",
            "source_disagreement": "DATA_DISAGREEMENT", "news_blackout": "NO_TRADE_NEWS",
            "session_filter": "NO_TRADE_SESSION", "risk_limit": "NO_TRADE_RISK", "duplicate_signal": "NO_TRADE_RISK",
            "system_paused": "SYSTEM_PAUSED", "unknown_error": "UNKNOWN"}
WATERFALL_ORDER = ("DATA_UNAVAILABLE", "DATA_STALE", "DATA_DISAGREEMENT", "NO_TRADE_NEWS", "NO_TRADE_SESSION",
                   "NO_TRADE_SETUP", "NO_TRADE_RISK", "SYSTEM_PAUSED", "UNKNOWN")


def waterfall(spec: StrategySpec, df: pd.DataFrame, g: Granularity, limits: RiskLimits, instrument: Instrument,
              costs: Costs, blackout: NewsBlackout | None, balance: float) -> dict[str, Any]:
    """Every candle of one standalone strategy/timeframe pair, by the FIRST rule that stopped it, grouped into the
    decision categories (data problems are never counted as an ordinary no-trade)."""
    from app.backtesting import attribution
    rep_ = attribution.report_one(spec, df, g, limits, instrument, costs, blackout, balance, bias=(df, g))
    if rep_.get("error"):
        return {"strategy": spec.id, "timeframe": g.value, "error": rep_["error"]}
    cats = {k: 0 for k in WATERFALL_ORDER}
    for code, v in (rep_.get("first_reason_all_candles") or {}).items():
        cats[CATEGORY.get(code, "NO_TRADE_SETUP")] += int(v["count"])
    steps, left = [], int(rep_["candles_evaluated"])
    for k in WATERFALL_ORDER:
        if cats[k]:
            left -= cats[k]
            steps.append({"stopped_by": k, "candles": cats[k], "remaining": left})
    top = sorted(((k, v["count"]) for k, v in (rep_.get("first_reason_candidates") or {}).items() if v["count"]),
                 key=lambda x: -x[1])[:8]
    return {"strategy": spec.id, "version": spec.version, "timeframe": g.value,
            "candles": rep_["candles_evaluated"], "candidate_setups": rep_["candidate_setups"],
            "approved": rep_["approved"], "steps": steps, "categories": cats,
            "first_reason_candidates": dict(top)}


# --- look-ahead -------------------------------------------------------------------------------------------------
def lookahead_check(spec: StrategySpec, m5: pd.DataFrame, setup_g: Granularity, bias_g: Granularity | None,
                    entry: bool, blackout: NewsBlackout | None, sample: int = 4000,
                    base_g: Granularity = Granularity.M5) -> str:
    """Cuts the FIVE-MINUTE data short and rebuilds everything (aggregation included): every decision up to the cut
    must be unchanged. Any difference means something peeked at a candle that had not closed yet."""
    base = m5.tail(min(len(m5), sample))
    if len(base) < 800:
        return "skipped (too little data)"
    far = base.index[-1] + pd.Timedelta(days=1)

    def run(b: pd.DataFrame) -> pd.DataFrame:
        s = aggregate(b, setup_g, far, base_g).candles
        h = aggregate(b, bias_g, far, base_g) if bias_g else None
        d = decide(spec, s, setup_g, h.candles if h else None, bias_g, blackout)
        if entry:
            d = entry_on_m5(d, setup_g, aggregate(b, Granularity.M5, far).candles)
        return d
    full = run(base)
    for cut in (int(len(base) * 0.7), int(len(base) * 0.9)):
        part = run(base.iloc[:cut])
        common = part.index
        a, b = full.loc[common, "decision"].astype(str).to_numpy(), part["decision"].astype(str).to_numpy()
        if not (a == b).all():
            return f"FAILED at cut {cut}"
    return "passed"


# --- ranking -------------------------------------------------------------------------------------------------------
def _tier(x: float | None, tiers: list[float]) -> int:
    if x is None:
        return 0
    for k, t in enumerate(tiers):
        if x >= t:
            return len(tiers) - k
    return 0


def rank_key(r: dict[str, Any], dq: dict[str, Any], cfg: dict[str, Any]) -> tuple[Any, ...]:
    """The brief's order: 1 positive OOS expectancy, 2 controlled drawdown, 3 profit factor after costs,
    4 stable months, 5 stable volatility regimes, 6 sample size, 7 data quality. Win rate and trade count are not
    used (expectancy only breaks exact ties)."""
    o, rk = r.get(r.get("evaluated_on") or "out_of_sample") or {}, cfg["ranking"]
    e = o.get("expectancy_r")
    dd = o.get("max_drawdown_pct")
    miss = dq.get("missing_share")
    pf = o.get("profit_factor")
    if pf is None and e is not None and e > 0:     # no losing trade at all: profit factor is unbounded
        pf = float("inf")
    return (bool(e is not None and e > 0),
            bool(dd is not None and dd <= rk["max_drawdown_pct"]),
            _tier(pf, rk["profit_factor_tiers"]),
            _tier(o.get("profitable_months_pct"), rk["profitable_months_tiers"]),
            _tier(o.get("volatility_regimes_profitable"), [1.0, 2 / 3, 0.5]),
            SAMPLE_RANK.get(str(r.get("sample_size")), 0),
            bool(miss is not None and miss <= rk["max_missing_share"]),
            float(e) if e is not None else -1e9)


def rank(results: list[dict[str, Any]], dq: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    ordered = sorted(results, key=lambda r: rank_key(r, dq, cfg), reverse=True)
    rows = []
    for i, r in enumerate(ordered, 1):
        o = r.get(r.get("evaluated_on") or "out_of_sample") or {}
        ev = r.get("evidence") or {}
        sc = r.get("scenarios") or {}
        rows.append({"rank": i, "strategy": r["strategy"], "combination": r["combination"],
                     "evaluated_on": r.get("evaluated_on"), "label": ev.get("label"),
                     "label_reasons": ev.get("reasons", [])[:4],
                     "stressed_expectancy_r": (sc.get("stressed") or {}).get("expectancy_r"),
                     "before_costs_expectancy_r": (sc.get("before_costs") or {}).get("expectancy_r"),
                     "expectancy_range_r": (r.get("uncertainty") or {}).get("expectancy_range_r"),
                     "family_luck": r.get("family_luck"),
                     "ambiguous_bar_share": o.get("ambiguous_bar_share"),
                     "oos_trades": o.get("trades", 0), "oos_expectancy_r": o.get("expectancy_r"),
                     "oos_max_drawdown_pct": o.get("max_drawdown_pct"), "oos_profit_factor": o.get("profit_factor"),
                     "profitable_months_pct": o.get("profitable_months_pct"),
                     "volatility_regimes_profitable": o.get("volatility_regimes_profitable"),
                     "sample_size": r.get("sample_size"), "lookahead": r.get("lookahead_check"),
                     "warnings": r.get("warnings", [])})
    return rows


# --- the whole experiment -----------------------------------------------------------------------------------------
def raw_checks(m5: pd.DataFrame) -> dict[str, int]:
    """Problems in the five-minute data as delivered, before any cleaning."""
    idx = pd.DatetimeIndex(m5.index)
    o, h, lo, c = (m5[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    bad = (h < np.maximum(o, c)) | (lo > np.minimum(o, c)) | (h < lo) | ~np.isfinite(o + h + lo + c)
    return {"duplicate_bars": int(idx.duplicated().sum()),
            "out_of_order_bars": int((np.diff(idx.asi8) < 0).sum()) if len(idx) > 1 else 0,
            "invalid_ohlc_bars": int(bad.sum())}


def design(cfg: dict[str, Any], specs: list[StrategySpec]) -> dict[str, Any]:
    keys = ("timeframes", "top_down", "costs", "cost_scenarios", "spread_widening", "splits", "evidence_gate",
            "starting_balance")
    return {"strategies": [{"id": s.id, "version": s.version,
                            "params": s.params.model_dump() if hasattr(s.params, "model_dump") else str(s.params)}
                           for s in specs], **{k: cfg.get(k) for k in keys}}


def run(m5: pd.DataFrame, limits: RiskLimits, instrument: Instrument, blackout: NewsBlackout | None,
        source: str, now: datetime | None = None, cfg: dict[str, Any] | None = None,
        check_lookahead: bool = True, folder: Path | None = None,
        manifest: dict[str, Any] | None = None,
        progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    now = now or datetime.now(UTC)
    raw = raw_checks(m5)
    if not m5.index.is_monotonic_increasing or raw["duplicate_bars"]:
        m5 = m5[~m5.index.duplicated(keep="last")].sort_index()
    costs, balance = costs_from(cfg), float(cfg["starting_balance"])
    tfs = [Granularity(x) for x in cfg["timeframes"]]
    base_g = Granularity(cfg.get("base_timeframe", "M5"))     # M5 for gold; a coarser base only for research markets
    if base_g is not Granularity.M5 and any(td.get("entry") for td in cfg["top_down"]):
        raise ValueError("a five-minute entry step needs five-minute data; this run's base is " + base_g.value)
    needed = [base_g, *tfs, *(Granularity(td[k]) for td in cfg["top_down"] for k in ("bias", "setup"))]
    aggs = {g: aggregate(m5, g, now, base_g) for g in dict.fromkeys(needed)}   # the base is always built
    base = aggs[base_g].candles
    if len(base) < 200:
        raise ValueError(f"only {len(base)} closed {base_g.value} candles: not enough to run the experiment")
    cuts = cuts_for(base, cfg)
    specs = [catalog.get(x) for x in cfg["strategies"]]
    dq = {**data_events(base, aggs, base_g), **raw}
    dsg = design(cfg, specs)
    d_hash, data_hash = registry.design_hash(dsg), registry.dataset_hash(base)
    sealed = bool((cfg.get("holdout") or {}).get("sealed", True))
    hold_state = "sealed" if sealed else registry.holdout_status(d_hash, str(cuts.out_of_sample), folder)
    standalone, top = [], []
    say = progress or (lambda _msg: None)
    total, step, t_run = len(specs) * (len(tfs) + len(cfg["top_down"])), 0, time.monotonic()
    for spec in specs:
        for g in tfs:
            step += 1
            say(f"[{step}/{total}] {spec.id} {g.value} ({time.monotonic() - t_run:.0f} s so far)")
            r = run_combo(spec, aggs[g], cuts, limits, instrument, costs, balance, blackout, cfg)
            r["lookahead_check"] = lookahead_check(spec, base, g, None, False, blackout, base_g=base_g) \
                if check_lookahead else "not run"
            standalone.append(r)
        for td in cfg["top_down"]:
            bg, sg = Granularity(td["bias"]), Granularity(td["setup"])
            step += 1
            say(f"[{step}/{total}] {spec.id} {bg.value} bias -> {sg.value}{' -> M5' if td.get('entry') else ''} "
                f"({time.monotonic() - t_run:.0f} s so far)")
            entry = aggs[Granularity.M5] if td.get("entry") else None
            r = run_combo(spec, aggs[sg], cuts, limits, instrument, costs, balance, blackout, cfg,
                          bias=aggs[bg], entry_m5=entry)
            r["lookahead_check"] = lookahead_check(spec, base, sg, bg, entry is not None, blackout, base_g=base_g) \
                if check_lookahead else "not run"
            top.append(r)
    for r in standalone + top:
        if str(r.get("lookahead_check", "")).startswith("FAILED"):
            raise LeakageError(f"{r['strategy']} {r['combination']}: look-ahead check {r['lookahead_check']}")
    say("rejection waterfall")
    falls = [waterfall(spec, aggs[g].candles, g, limits, instrument, costs, blackout, balance)
             for spec in specs for g in tfs if len(aggs[g].candles) >= 50] if cfg.get("waterfall", True) else []
    variants = len(standalone) + len(top)
    for r in standalone + top:
        r["holdout_status"] = hold_state
        r["family_luck"] = uncertainty.family_luck((r.get("uncertainty") or {}).get("share_not_positive"), variants)
        r["evidence"] = evidence_gate.label(r, dq, cfg["evidence_gate"])
    labels = [r["evidence"]["label"] for r in standalone + top]
    commit = registry.code_commit()
    run_id = f"exp-{now.strftime('%Y%m%dT%H%M%S')}-{d_hash[:6]}{data_hash[:6]}"
    reg = {"run_id": run_id, "created": now.isoformat(), "code_commit": commit, "dataset_hash": data_hash,
           "design_hash": d_hash,
           "provider_manifest": (manifest or {}).get("manifest_hash") or f"none ({source} | {dq.get('first_candle')}"
           f" to {dq.get('last_candle')} | one price per bar, no bid/ask)",
           "news_data": blackout.version() if blackout else "none", "periods": cuts.as_dict(),
           "holdout": hold_state, "cost_scenarios": list(cfg["cost_scenarios"]), "seeds": {"bootstrap": 7,
           "trade_order": 11}, "variants_tried": variants,
           "labels": {k: labels.count(k) for k in evidence_gate.LABELS if labels.count(k)}}
    return {
        "run_id": run_id, "registry": reg, "design": dsg,
        "multiple_testing": uncertainty.multiple_testing(variants),
        "cost_assumption": costs_model.ASSUMPTION,
        "created": now.isoformat(), "source": source, "instrument": instrument.name if hasattr(
            instrument, "name") else "XAU/USD", "base_timeframe": base_g.value, "periods": cuts.as_dict(),
        "same_for_all": {"starting_balance": balance, "risk_per_trade_usd": limits.risk_per_trade_usd,
                         "spread_usd": costs.spread_usd, "slippage_usd": costs.slippage_usd,
                         "commission_usd": costs.commission_usd, "financing_usd_per_day": costs.financing_usd_per_day,
                         "news_blackout": (blackout.version()["statement"] if blackout else "none"),
                         "session_rule": cfg["session_rule"], "splits": cfg["splits"],
                         "data_provider": source},
        "data_quality": dq,
        "waterfall": falls,
        "timeframes": {g.value: aggs[g].summary() for g in tfs},
        "standalone": {"results": standalone, "ranking": rank(standalone, dq, cfg)},
        "top_down": {"results": top, "ranking": rank(top, dq, cfg)},
        "warnings": [cfg["sensitive_warning"], costs_model.ASSUMPTION,
                     uncertainty.multiple_testing(variants)["warning"],
                     *(["The holdout is SEALED: rows are judged on the validation period and cannot become "
                        "PROVISIONAL LEADER until the design is frozen and the holdout unsealed."] if sealed else []),
                     "Sample-size labels are evidence levels only; none of them proves future profitability.",
                     "No winner is chosen from in-sample (training) results; rankings use out-of-sample only."],
        "note": "Past data only. Paper entries stay disabled until this evaluation is complete and reviewed.",
    }


def save(report: dict[str, Any], folder: Path | None = None) -> Path:
    folder = folder or OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    if report.get("registry"):
        registry.record(report["registry"], folder)
    path = folder / f"experiment-{report['created'][:19].replace(':', '')}.json"
    text = json.dumps(report, indent=1, default=str)
    path.write_text(text)
    (folder / "latest.json").write_text(text)
    return path


def latest(folder: Path | None = None) -> dict[str, Any] | None:
    p = (folder or OUT_DIR) / "latest.json"
    return json.loads(p.read_text()) if p.is_file() else None


# --- the dataset -----------------------------------------------------------------------------------------------------
def dataset(c: Any, source: str = "both", provider: str | None = None) -> tuple[pd.DataFrame, str]:
    """Five-minute candles from ONE provider: the app's own market data source (or `provider`, e.g. an imported
    Deriv history). `both` = what the provider serves now plus the five-minute archive stored from that same
    provider; `stored` = the archive only. Candles stored from any other provider are never mixed in."""
    from app.market_data.quality_service import in_trading_hours
    from app.storage.database import session_scope
    from app.storage.repositories import CandleRepository
    name = provider or c.provider.name
    if name != c.provider.name:
        source = "stored"                       # only the app's own provider can be downloaded live here
    with session_scope(c.sessions) as s:
        stored = CandleRepository(s).load(Granularity.M5, limit=500_000, source=name)
    if len(stored):                             # earlier imports may hold weekend prints: never use them
        stored = stored[in_trading_hours(pd.DatetimeIndex(stored.index), Granularity.M5.seconds)]
    if source == "stored":
        return stored, f"{name} (stored archive)"
    fresh = c.provider.candles(Granularity.M5, 100_000)
    both = pd.concat([stored, fresh[["open", "high", "low", "close", "volume"]]]) if len(stored) else fresh
    return both[~both.index.duplicated(keep="last")].sort_index(), f"{name} (live download + stored archive)"
