"""Forward record: every day, what each strategy version would have done the day before, on 5 to 60 minutes.

This is the "yesterday" check. It is kept apart from the timeframe experiment on purpose:
- it starts on `start` (config/forward.yaml) and only grows forward, one finished trading day at a time;
- each day is written once (data/forward/log.jsonl) with the strategy version, code commit, data provider and news
  rules, and never rewritten, so a strategy cannot be re-tuned against days that were already seen;
- it uses the same decisions, news rule, central costs and one-candle-later fills as the experiment, on the app's
  own stored five-minute candles (no extra price requests).

`summary()` adds the days up per strategy and timeframe and compares the forward average with the experiment's
evaluated-period average. A big gap after enough trades is a DRIFT warning: the past result is not holding up.
Nothing here places, changes or approves a trade.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from app.backtesting import costs_model, experiment, registry
from app.backtesting.aggregation import aggregate
from app.domain.enums import Granularity
from app.market_data.quality_service import in_trading_hours
from app.risk.news_blackout import NewsBlackout
from app.settings import ROOT
from app.strategy import catalog

CONFIG = ROOT / "config" / "forward.yaml"
OUT = ROOT / "data" / "forward" / "log.jsonl"
LEADERS_CONFIG = ROOT / "config" / "forward_leaders.yaml"
CANDIDATES_CONFIG = ROOT / "config" / "forward_candidates.yaml"
KILL_SWITCH_STATE = ROOT / "data" / "forward" / "kill_switch.json"   # read by the league: no reminders while stopped
_LAST_TRY: dict[str, datetime] = {}         # per log: load the archive at most hourly


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text()))


def _read(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except OSError:
        return []


def logged_days(path: Path = OUT) -> set[str]:
    return {r["day"] for r in _read(path)}


def day_result(m5: pd.DataFrame, day: date, specs: list[Any], tfs: list[Granularity], limits: Any, instrument: Any,
               blackout: NewsBlackout | None, exp_cfg: dict[str, Any], warmup_days: int = 30) -> list[dict[str, Any]]:
    """Trades each strategy/timeframe OPENED on `day` (UTC), judged on candles up to the end of the data."""
    lo = pd.Timestamp(day, tz=UTC)
    hi = lo + pd.Timedelta(days=1)
    m5 = m5[m5.index >= lo - pd.Timedelta(days=warmup_days)]
    m5 = m5[in_trading_hours(pd.DatetimeIndex(m5.index), Granularity.M5.seconds)]
    costs, balance = experiment.costs_from(exp_cfg), float(exp_cfg["starting_balance"])
    end_of_data = m5.index[-1] + pd.Timedelta(minutes=5) if len(m5) else hi
    out = []
    for spec in specs:
        for g in tfs:
            row: dict[str, Any] = {"strategy": spec.id, "version": spec.version, "timeframe": g.value}
            df = aggregate(m5, g, end_of_data.to_pydatetime()).candles
            if len(df) < 50 or not ((df.index >= lo) & (df.index < hi)).any():
                out.append({**row, "trades": 0, "note": "no candles that day (market closed or no data)"})
                continue
            dec = experiment.decide(spec, df, g, None, None, blackout)
            fast = g.value in exp_cfg["sensitive_timeframes"]
            sc = costs_model.scenario(exp_cfg, "central", fast)
            cs = costs_model.costs_for(costs, sc)
            sp = costs_model.spread_by_bar(pd.DatetimeIndex(df.index), cs.spread_usd,
                                           exp_cfg.get("spread_widening") if sc.get("widening") else None, blackout)
            r = experiment._period(df, dec, g, spec.params, limits, instrument, cs, balance, lo, None, sp,
                                   int(sc.get("entry_delay_bars", 0)))
            t = r.trades
            if len(t):
                t = t[(pd.to_datetime(t["entry_time"], utc=True) >= lo) & (pd.to_datetime(t["entry_time"], utc=True)
                                                                          < hi)]
            open_now = int((t["exit_reason"] == "END_OF_TEST").sum()) if len(t) else 0
            done = t[t["exit_reason"] != "END_OF_TEST"] if len(t) else t
            out.append({**row, "trades": len(done), "still_open": open_now,
                        "r": [round(float(x), 3) for x in done["r"]] if len(done) else [],
                        "pnl": round(float(done["pnl"].sum()), 2) if len(done) else 0.0,
                        "detail": [{"entry_time": str(x.entry_time), "side": x.side, "r": round(float(x.r), 3),
                                    "exit": x.exit_reason} for x in done.itertuples()][:20]})
    return out


def day_complete(m5: pd.DataFrame, day: date, now: datetime) -> bool:
    """A day can be written once the data reaches its end, or once the day is over and the market was closed from the
    last stored candle to midnight (a Friday ends at the 17:00 New York close; it must not wait for Monday)."""
    if m5.empty:
        return False
    end = pd.Timestamp(day, tz=UTC) + pd.Timedelta(days=1)
    last_close = m5.index[-1] + pd.Timedelta(minutes=5)
    if last_close >= end:
        return True
    from app.market_data.quality_service import open_hours_between
    return now >= end.to_pydatetime() and last_close >= pd.Timestamp(day, tz=UTC) and \
        open_hours_between(last_close.to_pydatetime(), end.to_pydatetime()) == 0


def record_day(day: date, rows: list[dict[str, Any]], meta: dict[str, Any], path: Path = OUT) -> bool:
    """Writes the day once. Returns False if it was already written (never overwritten)."""
    if day.isoformat() in logged_days(path):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps({"day": day.isoformat(), **meta, "rows": rows}, default=str) + "\n")
    return True


def run_once(c: Any, now: datetime | None = None, path: Path = OUT, cfg: dict[str, Any] | None = None,
             m5: pd.DataFrame | None = None) -> dict[str, Any]:
    """Logs every finished day since `start` that is not logged yet (at most `catch_up_days` per call)."""
    from app.context.point_in_time import backtest_blackout
    cfg = cfg or load_config()
    now = now or datetime.now(UTC)
    start = date.fromisoformat(str(cfg["start"]))
    done = logged_days(path)
    todo = [d for d in (start + timedelta(days=i) for i in range((now.date() - start).days))
            if d.isoformat() not in done and d.weekday() != 5][: int(cfg.get("catch_up_days", 5))]
    if not todo:
        return {"logged": [], "note": "up to date"}
    last = _LAST_TRY.get(str(path))
    if m5 is None and last and (now - last).total_seconds() < 3600:
        return {"logged": [], "note": "waiting for candles; next try within the hour"}
    _LAST_TRY[str(path)] = now
    if m5 is None:
        m5, _ = experiment.dataset(c, "stored")
    todo = [d for d in todo if day_complete(m5, d, now)]
    exp_cfg = experiment.load_config()
    specs = [catalog.get(x) for x in cfg.get("strategies") or exp_cfg["strategies"]]
    tfs = [Granularity(x) for x in cfg["timeframes"]]
    news = backtest_blackout(c.sessions, c.settings.news_blackouts_config)
    meta = {"recorded_at": now.isoformat(), "code_commit": registry.code_commit(), "provider": c.provider.name,
            "news_hash": news.version()["hash"], "costs": "central"}
    settle = int(cfg.get("settle_max_days", 0))
    logged, waiting = [], []
    for d in todo:
        rows = day_result(m5, d, specs, tfs, c.limits, c.instrument, news, exp_cfg,
                          int(cfg.get("warmup_days", 30)))
        # slow strategies hold for days: wait until that day's trades have closed (at most settle_max_days), so the
        # day is written once with real results instead of "still open"
        if settle and any(r.get("still_open") for r in rows) and (now.date() - d).days < settle:
            waiting.append(d.isoformat())
            break                                   # days are written in order
        if record_day(d, rows, meta, path):
            logged.append(d.isoformat())
    return {"logged": logged, **({"waiting_for_open_trades": waiting} if waiting else {})}


def run_leaders(c: Any, now: datetime | None = None, state: Path = KILL_SWITCH_STATE) -> dict[str, Any]:
    """The forward record of the strategies that passed the holdout (config/forward_leaders.yaml), in its own log.
    Then the kill switch: a strategy/timeframe that trips it gets one phone alert and its reminders stop."""
    cfg = load_config(LEADERS_CONFIG)
    out = run_once(c, now, ROOT / str(cfg["log"]), cfg)
    if cfg.get("kill_switch"):
        out["stopped"] = apply_kill_switch(c, leaders_summary(), state, now)
    return out


def kill_switch(r: list[float], ks: dict[str, Any]) -> dict[str, Any]:
    """Saint's stop rule (idea 2 of the 2026-12-13 review), fixed before any forward result was known.
    Trips when, after `first_trades` forward trades, the average is below `max_avg_r`, or at ANY point when the
    fall from the best running total is `max_drawdown_pct` of the demo account or more (one R = `r_pct` percent).
    It only stops reminders and says so; it never trades and never changes a rule."""
    n = len(r)
    eq = np.cumsum(r) if n else np.zeros(0)
    dd_r = float(np.max(np.maximum.accumulate(np.r_[0.0, eq]) - np.r_[0.0, eq])) if n else 0.0
    dd_pct = round(dd_r * float(ks["r_pct"]), 2)
    avg = float(np.mean(r)) if n else None
    reason = None
    if dd_pct >= float(ks["max_drawdown_pct"]):
        reason = f"drawdown {dd_pct:g}% of the account ({dd_r:.1f}R) reached the {ks['max_drawdown_pct']}% limit"
    elif n >= int(ks["first_trades"]) and avg is not None and avg < float(ks["max_avg_r"]):
        reason = f"average {avg:+.2f}R after {n} forward trades is below {float(ks['max_avg_r']):+.2f}R"
    return {"tripped": reason is not None, "reason": reason, "trades": n, "max_drawdown_r": round(dd_r, 2),
            "max_drawdown_pct": dd_pct}


def apply_kill_switch(c: Any, summ: dict[str, Any], state: Path = KILL_SWITCH_STATE,
                      now: datetime | None = None) -> list[str]:
    """Writes the stopped strategy/timeframes to `state` (the league reads it) and alerts once for each new one."""
    now = now or datetime.now(UTC)
    try:
        old = dict(json.loads(state.read_text()))
    except (OSError, ValueError):
        old = {}
    new: dict[str, Any] = {}
    for row in summ.get("rows") or []:
        ks = row.get("kill_switch") or {}
        if not ks.get("tripped"):
            continue
        key = f"{row['strategy']}:{row['timeframe']}"
        new[key] = old.get(key) or {"stopped_at": now.isoformat(), "reason": ks["reason"]}
        if key not in old:
            c.notifier.send(f"Gold kill switch: {row['strategy']} {row['timeframe']} stopped",
                            f"{ks['reason']}. Reminders for it are off from now. Re-test before anything else; "
                            "turning it back on is your decision (ask Claude). Demo only.", priority="high",
                            tags="octagonal_sign")
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(new, indent=1))
    return sorted(new)


def run_candidates(c: Any, now: datetime | None = None) -> dict[str, Any]:
    """Pre-registered new versions (config/forward_candidates.yaml), judged on forward days only, in their own log."""
    cfg = load_config(CANDIDATES_CONFIG)
    return run_once(c, now, ROOT / str(cfg["log"]), cfg)


def candidates_summary() -> dict[str, Any]:
    cfg = load_config(CANDIDATES_CONFIG)
    return {**summary(ROOT / str(cfg["log"]), None, cfg), "judgement": cfg.get("judgement")}


def leaders_summary() -> dict[str, Any]:
    cfg = load_config(LEADERS_CONFIG)
    rep = experiment.latest(ROOT / str(cfg["past_test_folder"]))
    return {**summary(ROOT / str(cfg["log"]), rep, cfg), "past_test": (rep or {}).get("run_id")}


def summary(path: Path = OUT, experiment_report: dict[str, Any] | None = None,
            cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    days = _read(path)
    agg: dict[tuple[str, str, str], dict[str, Any]] = {}
    for d in days:
        for row in d["rows"]:
            k = (row["strategy"], row["version"], row["timeframe"])
            a = agg.setdefault(k, {"r": [], "pnl": 0.0, "days": 0})
            a["r"] += row.get("r") or []
            a["pnl"] += row.get("pnl") or 0.0
            a["days"] += 1
            a.setdefault("dated", []).extend((d["day"], x) for x in row.get("r") or [])
    past: dict[tuple[str, str], float | None] = {}
    for r in ((experiment_report or {}).get("standalone") or {}).get("results") or []:
        o = r.get(r.get("evaluated_on") or "validation") or {}
        past[(r["strategy"], r["timeframe"])] = o.get("expectancy_r")
    min_trades, gap = int(cfg["drift"]["min_trades"]), float(cfg["drift"]["expectancy_gap_r"])
    ks_cfg = cfg.get("kill_switch") or None
    resumed = {str(k): str(v) for k, v in ((ks_cfg or {}).get("resumed") or {}).items()}
    rows = []
    for (sid, ver, tf), a in sorted(agg.items()):
        n = len(a["r"])
        fwd = round(float(np.mean(a["r"])), 3) if n else None
        ref = past.get((sid, tf))
        if n < min_trades:
            status = f"collecting ({n} of {min_trades} trades)"
        elif ref is None or fwd is None:
            status = "no past result to compare"
        elif fwd < ref - gap:
            status = "DRIFT: forward results are well below the past test"
        else:
            status = "in line with the past test"
        extra: dict[str, Any] = {}
        if ks_cfg:
            since = resumed.get(f"{sid}:{tf}", "")          # after a re-test, counting starts again from that day
            ks = kill_switch([x for day, x in a.get("dated", []) if day >= since], ks_cfg)
            extra["kill_switch"] = {**ks, **({"counting_from": since} if since else {})}
            if ks["tripped"]:
                status = f"STOPPED by the kill switch: {ks['reason']}"
        rows.append({"strategy": sid, "version": ver, "timeframe": tf, "days": a["days"], "trades": n,
                     "expectancy_r": fwd, "total_pnl": round(a["pnl"], 2), "past_expectancy_r": ref,
                     "status": status, **extra})
    last = days[-1] if days else None
    return {"start": str(cfg["start"]), "days_logged": len(days), "last_day": last["day"] if last else None,
            "yesterday": last["rows"] if last else [], "rows": rows,
            "note": "Forward record from the start date only; days are written once and never re-scored. "
                    "Paper record, no orders."}
