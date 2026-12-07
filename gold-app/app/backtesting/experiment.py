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

Nothing here is a forecast or a promise of profit. A sample-size label is an evidence level, not proof.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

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
    dec.loc[blocked, ["decision", "entry"]] = [Decision.NO_TRADE.value, np.nan]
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
            end: pd.Timestamp | None) -> BacktestResult:
    part = df if end is None else df[df.index < end]
    d = dec.loc[part.index].copy()
    if start is not None:
        d.loc[d.index < start, ["decision", "entry"]] = [Decision.NO_TRADE.value, np.nan]
    r = run_backtest(part, g, limits, instrument, hold, costs, balance, decisions=d)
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
    return m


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
        dec = _news(entry_on_m5(dec, g, run_df), Granularity.M5, blackout)
        hold = Hold(spec.params.max_hold_bars * (g.seconds // Granularity.M5.seconds))
    periods = {"training": (None, cuts.validation), "validation": (cuts.validation, cuts.out_of_sample),
               "out_of_sample": (cuts.out_of_sample, None)}
    for key, (start, end) in periods.items():
        r = _period(run_df, dec, run_g, hold, limits, instrument, costs, balance, start, end)
        if key == "out_of_sample":
            assert_fills_after_signals(r.trades)
            r2 = _period(run_df, dec, run_g, hold, limits, instrument, costs.scaled(2.0), balance, start, end)
            res["out_of_sample_double_costs"] = {"trades": len(r2.trades), "expectancy_r": round(float(
                r2.trades["r"].mean()), 3) if len(r2.trades) else None}
        part = run_df if end is None else run_df[run_df.index < end]
        m = measure(r, part, run_g, balance, blackout) if len(r.equity) else {"trades": 0}
        res[key] = _extra(r, m, part, run_g, balance, cfg)
    oos_n = int(res["out_of_sample"].get("trades") or 0)
    res["sample_size"] = sample_label(oos_n, cfg)
    if res["sample_size"] == "exploratory":
        res["warnings"].append(f"insufficient sample: {oos_n} out-of-sample trades (exploratory; under 30)")
    if g.value in cfg["sensitive_timeframes"] or (entry_m5 is not None and "M5" in cfg["sensitive_timeframes"]):
        res["warnings"].append(cfg["sensitive_warning"])
    return res


# --- data quality per combination ---------------------------------------------------------------------------------
def data_events(m5: pd.DataFrame, aggs: dict[Granularity, Aggregated]) -> dict[str, Any]:
    from app.market_data.quality_service import open_hours_between
    missing = base_missing_events(m5)
    idx = pd.DatetimeIndex(m5.index)
    stale = []
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        hours = open_hours_between((a + pd.Timedelta(minutes=5)).to_pydatetime(), b.to_pydatetime())
        if hours >= 0.5:                    # the M5 stale threshold in config/data_quality.yaml
            stale.append({"after": str(a), "before": str(b), "open_hours": round(hours, 2)})
    expected = len(m5) + len(missing)
    return {"m5_candles": len(m5), "missing_m5_candles": len(missing),
            "missing_share": round(len(missing) / expected, 4) if expected else None,
            "stale_events": len(stale), "stale_examples": stale[:10],
            "incomplete_buckets_dropped": {g.value: a.incomplete_dropped for g, a in aggs.items()},
            "note": "Missing or stale data is a data problem, never counted as a NO_TRADE decision."}


# --- look-ahead -------------------------------------------------------------------------------------------------
def lookahead_check(spec: StrategySpec, m5: pd.DataFrame, setup_g: Granularity, bias_g: Granularity | None,
                    entry: bool, blackout: NewsBlackout | None, sample: int = 4000) -> str:
    """Cuts the FIVE-MINUTE data short and rebuilds everything (aggregation included): every decision up to the cut
    must be unchanged. Any difference means something peeked at a candle that had not closed yet."""
    base = m5.tail(min(len(m5), sample))
    if len(base) < 800:
        return "skipped (too little data)"
    far = base.index[-1] + pd.Timedelta(days=1)

    def run(b: pd.DataFrame) -> pd.DataFrame:
        s = aggregate(b, setup_g, far).candles
        h = aggregate(b, bias_g, far) if bias_g else None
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
    o, rk = r.get("out_of_sample") or {}, cfg["ranking"]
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
        o = r.get("out_of_sample") or {}
        rows.append({"rank": i, "strategy": r["strategy"], "combination": r["combination"],
                     "oos_trades": o.get("trades", 0), "oos_expectancy_r": o.get("expectancy_r"),
                     "oos_max_drawdown_pct": o.get("max_drawdown_pct"), "oos_profit_factor": o.get("profit_factor"),
                     "profitable_months_pct": o.get("profitable_months_pct"),
                     "volatility_regimes_profitable": o.get("volatility_regimes_profitable"),
                     "sample_size": r.get("sample_size"), "lookahead": r.get("lookahead_check"),
                     "warnings": r.get("warnings", [])})
    return rows


# --- the whole experiment -----------------------------------------------------------------------------------------
def run(m5: pd.DataFrame, limits: RiskLimits, instrument: Instrument, blackout: NewsBlackout | None,
        source: str, now: datetime | None = None, cfg: dict[str, Any] | None = None,
        check_lookahead: bool = True) -> dict[str, Any]:
    cfg = cfg or load_config()
    now = now or datetime.now(UTC)
    costs, balance = costs_from(cfg), float(cfg["starting_balance"])
    tfs = [Granularity(x) for x in cfg["timeframes"]]
    aggs = {g: aggregate(m5, g, now) for g in tfs}
    base = aggs[Granularity.M5].candles
    if len(base) < 200:
        raise ValueError(f"only {len(base)} closed five-minute candles: not enough to run the experiment")
    cuts = cuts_for(base, cfg)
    specs = [catalog.get(x) for x in cfg["strategies"]]
    dq = data_events(base, aggs)
    standalone, top = [], []
    for spec in specs:
        for g in tfs:
            r = run_combo(spec, aggs[g], cuts, limits, instrument, costs, balance, blackout, cfg)
            r["lookahead_check"] = lookahead_check(spec, base, g, None, False, blackout) if check_lookahead \
                else "not run"
            standalone.append(r)
        for td in cfg["top_down"]:
            bg, sg = Granularity(td["bias"]), Granularity(td["setup"])
            entry = aggs[Granularity.M5] if td.get("entry") else None
            r = run_combo(spec, aggs[sg], cuts, limits, instrument, costs, balance, blackout, cfg,
                          bias=aggs[bg], entry_m5=entry)
            r["lookahead_check"] = lookahead_check(spec, base, sg, bg, entry is not None, blackout) \
                if check_lookahead else "not run"
            top.append(r)
    for r in standalone + top:
        if str(r.get("lookahead_check", "")).startswith("FAILED"):
            raise LeakageError(f"{r['strategy']} {r['combination']}: look-ahead check {r['lookahead_check']}")
    return {
        "created": now.isoformat(), "source": source, "instrument": instrument.name if hasattr(
            instrument, "name") else "XAU/USD", "base_timeframe": "M5", "periods": cuts.as_dict(),
        "same_for_all": {"starting_balance": balance, "risk_per_trade_usd": limits.risk_per_trade_usd,
                         "spread_usd": costs.spread_usd, "slippage_usd": costs.slippage_usd,
                         "commission_usd": costs.commission_usd, "financing_usd_per_day": costs.financing_usd_per_day,
                         "news_blackout": "recurring windows" if blackout else "none",
                         "session_rule": cfg["session_rule"], "splits": cfg["splits"],
                         "data_provider": source},
        "data_quality": dq,
        "timeframes": {g.value: aggs[g].summary() for g in tfs},
        "standalone": {"results": standalone, "ranking": rank(standalone, dq, cfg)},
        "top_down": {"results": top, "ranking": rank(top, dq, cfg)},
        "warnings": [cfg["sensitive_warning"],
                     "Sample-size labels are evidence levels only; none of them proves future profitability.",
                     "No winner is chosen from in-sample (training) results; rankings use out-of-sample only."],
        "note": "Past data only. Paper entries stay disabled until this evaluation is complete and reviewed.",
    }


def save(report: dict[str, Any], folder: Path | None = None) -> Path:
    folder = folder or OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"experiment-{report['created'][:19].replace(':', '')}.json"
    text = json.dumps(report, indent=1, default=str)
    path.write_text(text)
    (folder / "latest.json").write_text(text)
    return path


def latest(folder: Path | None = None) -> dict[str, Any] | None:
    p = (folder or OUT_DIR) / "latest.json"
    return json.loads(p.read_text()) if p.is_file() else None


# --- the dataset -----------------------------------------------------------------------------------------------------
def dataset(c: Any, source: str = "both") -> tuple[pd.DataFrame, str]:
    """Five-minute candles from ONE provider: the app's own market data source. `both` = what it serves now
    (Yahoo: about 60 days) plus the five-minute archive the worker stored from that same provider; `stored` = the
    archive only. Candles stored from any other provider are never mixed in."""
    from app.storage.database import session_scope
    from app.storage.repositories import CandleRepository
    name = c.provider.name
    with session_scope(c.sessions) as s:
        stored = CandleRepository(s).load(Granularity.M5, limit=500_000, source=name)
    if source == "stored":
        return stored, f"{name} (stored archive)"
    fresh = c.provider.candles(Granularity.M5, 100_000)
    both = pd.concat([stored, fresh[["open", "high", "low", "close", "volume"]]]) if len(stored) else fresh
    return both[~both.index.duplicated(keep="last")].sort_index(), f"{name} (live download + stored archive)"
