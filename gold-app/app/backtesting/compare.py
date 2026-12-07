"""Fair comparison of every strategy in app/strategy/catalog.py.

Same instrument, candles, period, starting balance, spread, slippage, risk limits and news-blackout rules for all.
Three separate periods, in time order:
  1. training   (first 50%): the rules were written before looking; reported with the default settings only;
  2. validation (next 25%): chooses between each strategy's few preset candidates (never anything else);
  3. out-of-sample (last 25%): the chosen settings, run once. Only these numbers decide acceptance.
Then a walk-forward test over the whole history (choose on a rolling window, judge on the next one).
Buy-and-hold of 1 ounce is reported as a benchmark. Nothing here is a forecast.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from app.backtesting.anti_leakage import LeakageError, assert_fills_after_signals, assert_no_lookahead
from app.backtesting.engine import BacktestResult, Costs, run_backtest
from app.backtesting.metrics import as_jsonable
from app.domain.enums import Decision, Granularity, Regime
from app.indicators.volatility import atr, percentile_rank
from app.market_data.base import resample
from app.risk.limits import Instrument, RiskLimits
from app.risk.news_blackout import NewsBlackout
from app.settings import ROOT
from app.strategy.catalog import COLUMNS, StrategySpec, all_strategies
from app.strategy.regime import regimes
from app.strategy.smc.concepts import session_of

ACCEPTANCE = ROOT / "config" / "acceptance.yaml"
VERSIONS_DIR = ROOT / "data" / "strategy_versions"
HTF = {Granularity.M15: Granularity.H1, Granularity.H1: Granularity.H4, Granularity.H4: Granularity.D,
       Granularity.D: Granularity.D}


def htf_for(df: pd.DataFrame, g: Granularity) -> tuple[pd.DataFrame, Granularity]:
    """The higher timeframe is built from the same candles (so both are cut at the same moment). A still-open
    higher-timeframe candle is never used: the SMC alignment only takes candles that have closed."""
    hg = HTF[g]
    return (resample(df, hg) if hg is not g else df.iloc[0:0]), hg


def decisions_for(spec: StrategySpec, df: pd.DataFrame, g: Granularity, params: Any,
                  blackout: NewsBlackout | None,
                  bias: tuple[pd.DataFrame, Granularity] | None = None) -> pd.DataFrame:
    """`bias` overrides where the higher timeframe comes from (the M5-H1 experiment reads it from the same
    timeframe in standalone mode)."""
    htf, hg = bias if bias is not None else htf_for(df, g)
    dec = spec.decide(df, htf, g, hg, params, None)[COLUMNS].copy()
    if blackout is not None:                         # identical news rule for every strategy
        close_t = df.index + pd.Timedelta(seconds=g.seconds)
        blocked = np.array([blackout.active(t.to_pydatetime()) is not None for t in close_t])
        dec.loc[blocked, "decision"] = Decision.NO_TRADE.value
    return dec


def _run(spec: StrategySpec, df: pd.DataFrame, g: Granularity, params: Any, limits: RiskLimits,
         instrument: Instrument, costs: Costs, blackout: NewsBlackout | None, start: pd.Timestamp | None,
         balance: float, bias: tuple[pd.DataFrame, Granularity] | None = None) -> BacktestResult:
    dec = (decisions_for(spec, df, g, params, blackout) if bias is None
           else decisions_for(spec, df, g, params, blackout, bias))
    if start is not None:                            # earlier candles are warm-up only: no trades from them
        dec.loc[dec.index < start, "decision"] = Decision.NO_TRADE.value
    r = run_backtest(df, g, limits, instrument, params, costs, balance, decisions=dec)
    if start is not None:
        r.equity = r.equity[r.equity.index >= start]
    return r


# --- the measurements ---------------------------------------------------------------------------------------------
def _losing_run(pnl: pd.Series) -> int:
    best = run = 0
    for x in pnl:
        run = run + 1 if x <= 0 else 0
        best = max(best, run)
    return best


def _group(trades: pd.DataFrame, key: pd.Series) -> dict[str, dict[str, float | int]]:
    out: dict[str, dict[str, float | int]] = {}
    for k, t in trades.groupby(key):
        out[str(k)] = {"trades": len(t), "pnl": round(float(t["pnl"].sum()), 2),
                       "avg_r": round(float(t["r"].mean()), 3), "win_rate": round(float((t["pnl"] > 0).mean()), 3)}
    return out


def measure(r: BacktestResult, df: pd.DataFrame, g: Granularity, balance: float,
            blackout: NewsBlackout | None = None) -> dict[str, Any]:
    """Everything the brief asks for, in dollars AND in R (1R = the planned risk at entry)."""
    t, eq = r.trades, r.equity
    n = len(t)
    m: dict[str, Any] = {"trades": n, "start": str(eq.index[0]) if len(eq) else None,
                         "end": str(eq.index[-1]) if len(eq) else None}
    if not n:
        return m
    pnl = t["pnl"]
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    peak = eq.cummax()
    dd = (peak - eq)
    i = int(dd.to_numpy().argmax()) if len(dd) else 0
    gross_win, gross_loss = float(wins.sum()), float(-losses.sum())
    total = float(pnl.sum())
    top5 = float(pnl.sort_values(ascending=False).head(5).clip(lower=0).sum())
    m.update({
        "win_rate": round(float(len(wins) / n), 4),
        "avg_win": round(float(wins.mean()), 2) if len(wins) else None,
        "avg_loss": round(float(losses.mean()), 2) if len(losses) else None,
        "largest_loss": round(float(pnl.min()), 2),
        "largest_loss_r": round(float(t["r"].min()), 3),
        "profit_factor": round(gross_win / gross_loss, 3) if gross_loss > 0 else None,
        "expectancy_usd": round(total / n, 2),
        "expectancy_r": round(float(t["r"].mean()), 3),
        "total_pnl": round(total, 2),
        "return_pct": round(total / balance, 4),
        "max_drawdown_usd": round(float(dd.iloc[i]), 2) if len(dd) else 0.0,
        "max_drawdown_pct": round(float(dd.iloc[i] / peak.iloc[i]), 4) if len(dd) and peak.iloc[i] > 0 else 0.0,
        "max_consecutive_losses": _losing_run(pnl),
        "pct_reach_1r": round(float((t["mfe_r"] >= 1).mean()), 3),
        "pct_reach_2r": round(float((t["mfe_r"] >= 2).mean()), 3),
        "top5_share_of_profit": round(top5 / total, 3) if total > 0 else None,
    })
    sig = pd.DatetimeIndex(t["signal_time"])
    rank = percentile_rank(atr(df) / df["close"], 500).reindex(sig).to_numpy()
    reg = regimes(df).reindex(sig).to_numpy()
    m["by_direction"] = _group(t, t["side"])
    m["by_month"] = _group(t, pd.Series(sig.tz_convert("UTC").strftime("%Y-%m"), index=t.index))
    m["by_session"] = _group(t, pd.Series([session_of(x) for x in sig], index=t.index)) \
        if g in (Granularity.M15, Granularity.H1, Granularity.H4) else {}
    m["by_volatility"] = _group(t, pd.Series(np.where(np.isnan(rank), "unknown", np.where(
        rank < 1 / 3, "low", np.where(rank < 2 / 3, "normal", "high"))), index=t.index))
    m["by_regime"] = _group(t, pd.Series(np.where(np.isin(reg, [Regime.TREND_UP.value, Regime.TREND_DOWN.value]),
                                                  "trending", "non_trending"), index=t.index))
    if blackout is not None:
        near = [any(blackout.active((x + pd.Timedelta(hours=h)).to_pydatetime()) is not None
                    for h in range(-24, 25, 2)) for x in sig]
        m["by_news"] = _group(t, pd.Series(np.where(near, "within 24h of a news window", "quiet"), index=t.index))
    return as_jsonable(m)


def accept(m: dict[str, Any], rules: dict[str, Any], lookahead_ok: bool) -> dict[str, Any]:
    checks = []

    def add(name: str, need: str, have: Any, ok: bool) -> None:
        checks.append({"rule": name, "need": need, "have": have, "ok": bool(ok)})
    n = int(m.get("trades") or 0)
    add("enough trades", f"{rules['min_trades']}+", n, n >= rules["min_trades"])
    e = m.get("expectancy_r")
    add("positive expectancy (R per trade, after costs)", f"> {rules['min_expectancy_r']}", e,
        e is not None and e > rules["min_expectancy_r"])
    pf = m.get("profit_factor")
    add("profit factor", f"> {rules['min_profit_factor']}", pf, pf is not None and pf > rules["min_profit_factor"])
    dd = m.get("max_drawdown_pct")
    add("max drawdown", f"< {rules['max_drawdown_pct']:.0%}", dd, dd is not None and dd < rules["max_drawdown_pct"])
    w = m.get("largest_loss_r")
    add("no catastrophic loss", f"worst trade >= {rules['worst_trade_r']}R", w,
        w is not None and w >= rules["worst_trade_r"])
    s = m.get("top5_share_of_profit")
    add("not carried by a few trades", f"top 5 <= {rules['max_top5_share']:.0%} of profit", s,
        s is not None and s <= rules["max_top5_share"])
    if rules.get("require_both_regimes", True):
        br = m.get("by_regime") or {}
        ok = all((br.get(k) or {}).get("pnl", 0) > 0 for k in ("trending", "non_trending"))
        add("works trending and non-trending", "profit in both", {k: v.get("pnl") for k, v in br.items()}, ok)
    add("no look-ahead", "truncation test passes", "passed" if lookahead_ok else "FAILED", lookahead_ok)
    return {"accepted": all(c["ok"] for c in checks), "checks": checks}


def _score(m: dict[str, Any], min_trades: int) -> float:
    if int(m.get("trades") or 0) < min_trades:
        return -math.inf
    return float(m.get("expectancy_r") or 0.0)


def buy_and_hold(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, costs: Costs) -> dict[str, Any]:
    part = df[(df.index >= start) & (df.index <= end)]
    if len(part) < 2:
        return {}
    first, last = float(part["open"].iloc[0]), float(part["close"].iloc[-1])
    return {"one_ounce_pnl": round(last - first - costs.spread_usd - costs.slippage_usd, 2),
            "price_return_pct": round(last / first - 1, 4)}


def lookahead_ok(spec: StrategySpec, df: pd.DataFrame, g: Granularity, params: Any) -> bool:
    sample = df.tail(min(len(df), 2500))
    n = len(sample)
    if n < 600:
        return True
    try:
        assert_no_lookahead(lambda d: decisions_for(spec, d, g, params, None), sample,
                            cuts=[int(n * 0.6), int(n * 0.8), n - 3])
        return True
    except LeakageError:
        return False


def compare(df: pd.DataFrame, g: Granularity, limits: RiskLimits, instrument: Instrument,
            costs: Costs = Costs(), balance: float = 10_000.0, blackout: NewsBlackout | None = None,
            specs: list[StrategySpec] | None = None, min_val_trades: int = 10, walk_folds: int = 4,
            source: str = "") -> dict[str, Any]:
    specs = specs or all_strategies()
    rules = yaml.safe_load(ACCEPTANCE.read_text())
    n = len(df)
    i_val, i_oos = int(n * 0.5), int(n * 0.75)
    t_val, t_oos = df.index[i_val], df.index[i_oos]
    periods = {"training": (df.index[0], df.index[i_val - 1]), "validation": (t_val, df.index[i_oos - 1]),
               "out_of_sample": (t_oos, df.index[-1])}
    report: dict[str, Any] = {
        "created": datetime.now(UTC).isoformat(), "granularity": g.value, "htf": HTF[g].value, "candles": n,
        "source": source, "periods": {k: [str(a), str(b)] for k, (a, b) in periods.items()},
        "same_for_all": {"spread_usd": costs.spread_usd, "slippage_usd": costs.slippage_usd,
                         "starting_balance": balance, "risk_per_trade_usd": limits.risk_per_trade_usd,
                         "news_blackout": "recurring windows" if blackout else "none"},
        "acceptance_rules": rules, "strategies": [],
        "benchmark_buy_and_hold": {k: buy_and_hold(df, a, b, costs) for k, (a, b) in periods.items()},
        "note": "Past results only. No result here promises future profit.",
    }
    for spec in specs:
        train_df = df.iloc[:i_val]
        val_df, oos_df = df.iloc[:i_oos], df
        train = measure(_run(spec, train_df, g, spec.params, limits, instrument, costs, blackout, None, balance),
                        train_df, g, balance, blackout)
        val_runs = {}
        for k, cand in enumerate(spec.candidates or [spec.params]):
            r = _run(spec, val_df, g, cand, limits, instrument, costs, blackout, t_val, balance)
            r.trades = r.trades[r.trades["signal_time"] >= t_val].reset_index(drop=True)
            val_runs[k] = measure(r, val_df, g, balance, blackout)
        best = max(val_runs, key=lambda k: (_score(val_runs[k], min_val_trades), -k))
        chosen = (spec.candidates or [spec.params])[best]
        r = _run(spec, oos_df, g, chosen, limits, instrument, costs, blackout, t_oos, balance)
        r.trades = r.trades[r.trades["signal_time"] >= t_oos].reset_index(drop=True)
        assert_fills_after_signals(r.trades)
        oos = measure(r, oos_df, g, balance, blackout)
        r2 = _run(spec, oos_df, g, chosen, limits, instrument, costs.scaled(2.0), blackout, t_oos, balance)
        r2.trades = r2.trades[r2.trades["signal_time"] >= t_oos].reset_index(drop=True)
        oos_2x = measure(r2, oos_df, g, balance)
        la = lookahead_ok(spec, df, g, chosen)
        wf = walk_forward(spec, df, g, limits, instrument, costs, blackout, balance, walk_folds, min_val_trades)
        entry = {"id": spec.id, "version": spec.version, "description": spec.info.get("description", ""),
                 "created": str(spec.info.get("created", "")),
                 "known_weaknesses": spec.info.get("known_weaknesses", []),
                 "chosen_settings": chosen.model_dump(), "chosen_index": best,
                 "training": train, "validation": val_runs[best],
                 "validation_all_candidates": {str(k): {"trades": v.get("trades"), "expectancy_r": v.get(
                     "expectancy_r")} for k, v in val_runs.items()},
                 "out_of_sample": oos, "out_of_sample_double_costs": _brief(oos_2x),
                 "data_gap_share": gap_share(r.trades, df, g), "walk_forward": wf,
                 "lookahead_check": "passed" if la else "FAILED",
                 "acceptance": accept(oos, rules, la)}
        report["strategies"].append(entry)
    return report


def walk_forward(spec: StrategySpec, df: pd.DataFrame, g: Granularity, limits: RiskLimits,
                 instrument: Instrument, costs: Costs, blackout: NewsBlackout | None, balance: float,
                 folds: int, min_trades: int) -> dict[str, Any]:
    """Rolling: window k chooses among the candidates, window k+1 judges. Only judged windows count."""
    n = len(df)
    edges = [int(n * x) for x in np.linspace(0.2, 1.0, folds + 2)]
    cands = spec.candidates or [spec.params]
    pnl, trades = 0.0, 0
    rows: list[dict[str, Any]] = []
    all_r: list[float] = []
    for k in range(folds):
        a, b, c = edges[k], edges[k + 1], edges[k + 2]
        choose = {j: measure(_trim(_run(spec, df.iloc[:b], g, p, limits, instrument, costs, blackout,
                                        df.index[a], balance), df.index[a]), df.iloc[:b], g, balance)
                  for j, p in enumerate(cands)}
        best = max(choose, key=lambda j: (_score(choose[j], min_trades // 2), -j))
        r = _trim(_run(spec, df.iloc[:c], g, cands[best], limits, instrument, costs, blackout, df.index[b], balance),
                  df.index[b])
        all_r += list(r.trades["r"]) if len(r.trades) else []
        fold_pnl = round(float(r.trades["pnl"].sum()), 2) if len(r.trades) else 0.0
        rows.append({"judged": [str(df.index[b]), str(df.index[c - 1])], "chosen_index": best,
                     "trades": len(r.trades), "pnl": fold_pnl})
        pnl += fold_pnl
        trades += len(r.trades)
    return {"folds": rows, "trades": trades, "pnl": round(pnl, 2),
            "expectancy_r": round(float(np.mean(all_r)), 3) if all_r else None,
            "profitable_folds": sum(1 for x in rows if x["pnl"] > 0)}


def gap_share(trades: pd.DataFrame, df: pd.DataFrame, g: Granularity, window: int = 48) -> float | None:
    """Share of trades whose signal came within `window` candles after a missing candle: how much the results lean
    on broken data."""
    if not len(trades):
        return None
    from app.strategy.smc.strategy import _gaps
    gap = pd.Series(_gaps(pd.DatetimeIndex(df.index), g.seconds).astype(int), index=df.index)
    near = gap.rolling(window, min_periods=1).max() > 0
    return round(float(near.reindex(pd.DatetimeIndex(trades["signal_time"])).fillna(False).mean()), 3)


def _trim(r: BacktestResult, start: pd.Timestamp) -> BacktestResult:
    if len(r.trades):
        r.trades = r.trades[r.trades["signal_time"] >= start].reset_index(drop=True)
    return r


def save_versions(report: dict[str, Any], paper: dict[str, Any] | None = None, live_id: str = "vol_breakout",
                  folder: Path | None = None) -> list[Path]:
    """Appends each strategy's results to its version file: id, version, rules, settings, creation date,
    training / validation / out-of-sample / paper results and known weaknesses."""
    folder = folder or VERSIONS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for s in report["strategies"]:
        path = folder / f"{s['id']}-{s['version']}.json"
        doc = json.loads(path.read_text()) if path.is_file() else {
            "id": s["id"], "version": s["version"], "rules": s["description"], "created": s["created"],
            "known_weaknesses": s["known_weaknesses"], "runs": []}
        doc["runs"].append({"run": report["created"], "granularity": report["granularity"],
                            "source": report["source"], "periods": report["periods"],
                            "settings": s["chosen_settings"], "training": _brief(s["training"]),
                            "validation": _brief(s["validation"]), "out_of_sample": _brief(s["out_of_sample"]),
                            "walk_forward": {k: s["walk_forward"][k] for k in ("trades", "pnl", "expectancy_r")},
                            "accepted": s["acceptance"]["accepted"],
                            "paper": paper if s["id"] == live_id else "not paper traded"})
        path.write_text(json.dumps(doc, indent=1, default=str))
        out.append(path)
    return out


def _brief(m: dict[str, Any]) -> dict[str, Any]:
    keys = ("trades", "win_rate", "expectancy_r", "profit_factor", "total_pnl", "max_drawdown_pct",
            "largest_loss_r", "max_consecutive_losses")
    return {k: m.get(k) for k in keys}
