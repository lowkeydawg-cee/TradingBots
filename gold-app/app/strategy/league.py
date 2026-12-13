"""Strategy league: every strategy in the catalog trades a pretend account on the live gold candles, side by side,
under identical costs, risk limits and news rules (the same backtester as the tests). Counting starts on the league's
start date, so every result is on prices no strategy was built on.

It also sends the entry reminders: a phone alert when a strategy's rules are all met on a just-closed candle, and a
heads-up when a setup is forming. Reminders are advice only. Nothing here places an order: making a strategy the one
the app trades is the owner's decision, and even then the risk engine approves every order.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

from app import reminders
from app.backtesting import compare as comparison
from app.backtesting.engine import BacktestResult, Costs
from app.container import Container
from app.domain.enums import Decision, Granularity
from app.logging_config import get_logger
from app.settings import ROOT
from app.strategy import gold_breakout
from app.strategy.catalog import StrategySpec, all_strategies
from app.strategy.smc import strategy as smc_strategy

log = get_logger("league")
CONFIG = ROOT / "config" / "league.yaml"
SNAPSHOT = ROOT / "data" / "league.json"
ALERTED = ROOT / "data" / "league_alerts.json"
KILL_SWITCH = ROOT / "data" / "forward" / "kill_switch.json"   # written by app/backtesting/forward.run_leaders
NAMES = {"smc_strict_v1": "Smart Money (strict)", "smc_balanced_v1": "Smart Money (balanced)",
         "ema_atr_benchmark_v1": "EMA benchmark", "ema_trend": "EMA trend", "vol_breakout": "Breakout",
         "mean_reversion": "Mean reversion"}
TF = {"M5": "5 min", "M10": "10 min", "M15": "15 min", "M30": "30 min", "H1": "1 hour", "H4": "4 hours", "D": "daily"}


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


# --- the scoreboard -------------------------------------------------------------------------------------------------
def standings(spec: StrategySpec, df: pd.DataFrame, g: Granularity, c: Container, start: pd.Timestamp,
              cfg: dict[str, Any], rules: dict[str, Any], balance: float = 10_000.0) -> dict[str, Any]:
    r: BacktestResult = comparison._run(spec, df, g, spec.params, c.limits, c.instrument, Costs(), c.blackout,
                                        start, balance)
    t = r.trades[r.trades["signal_time"] >= start]
    closed, open_ = t[t["exit_reason"] != "END_OF_TEST"], t[t["exit_reason"] == "END_OF_TEST"]
    r.trades = closed.reset_index(drop=True)
    m = comparison.measure(r, df, g, balance) if len(closed) else {"trades": 0}
    n = int(m.get("trades") or 0)
    checks: dict[str, Any] = comparison.accept(m, rules, True) if n else {"accepted": False, "checks": []}
    if n >= cfg["min_trades"] and checks["accepted"]:
        status = "ready"
    elif n >= cfg["bench_after"] and (m.get("expectancy_r") or 0) < 0:
        status = "benched"
    else:
        status = "proving"
    last = open_.iloc[-1] if len(open_) else None
    return {
        "id": spec.id, "name": NAMES.get(spec.id, spec.id), "version": spec.version, "timeframe": g.value,
        "closed_trades": n, "needed": cfg["min_trades"], "win_rate": m.get("win_rate"),
        "pnl": m.get("total_pnl", 0.0), "expectancy_r": m.get("expectancy_r"), "profit_factor": m.get("profit_factor"),
        "max_drawdown_pct": m.get("max_drawdown_pct"), "status": status,
        "failed_checks": [x["rule"] for x in checks["checks"] if not x["ok"]],
        "open_trade": None if last is None else {"side": last["side"], "entry": float(last["entry"]),
                                                 "stop": float(last["stop"]), "target": float(last["target"]),
                                                 "since": str(last["entry_time"]),
                                                 "unrealized": round(float(last["pnl"]), 2)},
        "recent": [{"time": str(x["entry_time"]), "side": x["side"], "pnl": round(float(x["pnl"]), 2),
                    "r": round(float(x["r"]), 2), "exit": x["exit_reason"]} for _, x in closed.tail(5).iterrows()],
    }


# --- reminders ------------------------------------------------------------------------------------------------------
def _units(c: Container, entry: float, stop: float) -> float:
    dist = abs(entry - stop)
    return math.floor(c.limits.risk_per_trade_usd / dist * 100) / 100 if dist > 0 else 0.0


def entry_alert(spec: StrategySpec, g: Granularity, row: pd.Series, row_time: pd.Timestamp, c: Container,
                record: dict[str, Any]) -> tuple[str, str]:
    side = str(row["decision"])
    entry, stop, target = float(row["entry"]), float(row["stop"]), float(row["target"])
    rr = abs(target - entry) / abs(entry - stop) if entry != stop else 0.0
    title = f"Gold {side}: {NAMES.get(spec.id, spec.id)}, {TF[g.value]}"
    body = (f"Rules met on the candle that closed {(row_time + pd.Timedelta(seconds=g.seconds)):%a %d %b %H:%M} UTC.\n"
            f"Entry near {entry:,.2f}, stop {stop:,.2f}, target {target:,.2f} ({rr:.1f}R). "
            f"Size for ${c.limits.risk_per_trade_usd:,.0f} risk: about {_units(c, entry, stop):g} oz.\n"
            f"League record: {record['closed_trades']} closed trades, ${record['pnl'] or 0:,.2f}.\n"
            "Rules met is not a promise: about half of trades lose. Demo only.")
    return title, body


def forming(spec: StrategySpec, g: Granularity, df: pd.DataFrame, c: Container) -> tuple[str, str, str] | None:
    """(dedupe key, title, body) when a setup is close, else None."""
    if spec.id == "vol_breakout":
        s = gold_breakout.signals(df, spec.params).iloc[-1]
        a, close = float(s["atr"]), float(df["close"].iloc[-1])
        if not math.isfinite(a) or s["decision"] != Decision.NO_TRADE.value:
            return None
        if s["regime"] == "TREND_UP" and 0 <= float(s["upper"]) - close <= 0.25 * a:
            lvl, side, word = float(s["upper"]), "BUY", "above"
        elif s["regime"] == "TREND_DOWN" and 0 <= close - float(s["lower"]) <= 0.25 * a:
            lvl, side, word = float(s["lower"]), "SELL", "below"
        else:
            return None
        return (f"{spec.id}:{g.value}:form:{side}:{lvl:.2f}", f"Gold getting close: Breakout {side}, {TF[g.value]}",
                f"Gold {close:,.2f} is within a quarter ATR of the breakout level {lvl:,.2f}. A {TF[g.value]} candle "
                f"closing {word} it would be a {side} signal. Nothing to do yet.")
    if spec.id.startswith("smc_"):
        htf, hg = comparison.htf_for(df, g)
        p = smc_strategy.latest(df, htf, g, hg, spec.params, c.blackout)
        if not p.reason_codes or p.reason_codes[-1] != "NO_ZONE_RETEST" or not p.liquidity_event:
            return None
        side = "BUY" if p.structure_state.get("htf_bias") == "bullish" else "SELL"
        ev = p.liquidity_event
        return (f"{spec.id}:{g.value}:form:{ev['bar_time']}",
                f"Gold setup forming: {NAMES.get(spec.id, spec.id)} {side}, {TF[g.value]}",
                f"{ev['type'].capitalize()} at {ev['level']:,.2f}, then the structure broke in the "
                f"{'bullish' if side == 'BUY' else 'bearish'} direction. Waiting for price to come back into an "
                "order block or fair value gap with a confirming candle. Nothing to do yet.")
    return None


def _quiet(cfg: dict[str, Any], now: datetime) -> bool:
    q = (cfg.get("alerts") or {}).get("quiet_hours") or []
    if len(q) != 2:
        return False
    h = now.astimezone(ZoneInfo(cfg["alerts"].get("timezone", "UTC"))).hour
    a, b = int(q[0]), int(q[1])
    return (a <= h < b) if a < b else (h >= a or h < b)


def _seen(path: Path) -> list[str]:
    try:
        return list(json.loads(path.read_text()))
    except (OSError, ValueError):
        return []


# --- one pass -------------------------------------------------------------------------------------------------------
def _stopped(path: Path) -> set[str]:
    try:
        return set(json.loads(path.read_text()))
    except (OSError, ValueError):
        return set()


def run_once(c: Container, now: datetime | None = None, cfg: dict[str, Any] | None = None, refresh: bool = True,
             snapshot: Path = SNAPSHOT, alerted: Path = ALERTED, kill_switch: Path = KILL_SWITCH,
             reminders_folder: Path = reminders.FOLDER) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    cfg = cfg or load_config()
    rules = yaml.safe_load(comparison.ACCEPTANCE.read_text())
    start = pd.Timestamp(cfg["start"], tz="UTC")
    seen = _seen(alerted)
    alerts_cfg = cfg.get("alerts") or {}
    quiet = _quiet(cfg, now) or c.blackout.active(now) is not None
    stopped = _stopped(kill_switch)                 # the kill switch turned these reminders off
    rows, sent = [], []
    specs = [s for s in all_strategies() if s.info.get("league", True)]   # research-only versions stay out
    for tf in cfg["timeframes"]:
        g = Granularity(tf)
        if refresh:
            try:
                c.candles.refresh(g, 500)
            except Exception as exc:  # stale data: the scoreboard waits, and no reminder is sent on old candles
                log.warning("league_refresh_failed", granularity=g.value, error=type(exc).__name__)
        df = c.candles.load(g, limit=int(cfg["history"].get(tf, 3000)))
        if len(df) < 300:
            continue
        last_t = df.index[-1]
        fresh = now - (last_t + pd.Timedelta(seconds=g.seconds)).to_pydatetime() <= pd.Timedelta(
            seconds=g.seconds + 6 * 3600).to_pytimedelta()
        for spec in specs:
            if spec.info.get("league_timeframes") and tf not in spec.info["league_timeframes"]:
                continue                                    # only the timeframes it was tested on
            if spec.id.startswith("smc_") and g is Granularity.D:   # no higher timeframe above daily: never trades
                continue
            try:
                rec = standings(spec, df, g, c, start, cfg, rules)
            except Exception as exc:  # one strategy failing must not stop the others
                log.error("league_strategy_failed", strategy=spec.id, error=f"{type(exc).__name__}: {exc}"[:200])
                continue
            rec["kill_switch_stopped"] = f"{spec.id}:{g.value}" in stopped
            rows.append(rec)
            ready_key = f"{spec.id}:{g.value}:ready"
            if rec["status"] == "ready" and ready_key not in seen:
                seen.append(ready_key)
                c.notifier.send(f"Gold league: {rec['name']} {TF[g.value]} has met every rule",
                                f"{rec['closed_trades']} pretend trades, ${rec['pnl']:,.2f}. Ask Claude to propose "
                                "it; switching what the app trades is your decision.", tags="trophy")
            if not fresh or quiet or rec["kill_switch_stopped"]:
                continue
            dec = comparison.decisions_for(spec, df.tail(int(cfg["history"].get(tf, 3000))), g, spec.params, c.blackout)
            row = dec.iloc[-1]
            live_dup = spec.id == "vol_breakout" and g is c.settings.granularity   # the main alert covers it
            key = f"{spec.id}:{g.value}:{last_t.isoformat()}"
            if alerts_cfg.get("entries", True) and row["decision"] != Decision.NO_TRADE.value and not live_dup \
                    and key not in seen:
                seen.append(key)
                rid = reminders.reminder_id(key)
                c.notifier.send(*entry_alert(spec, g, row, last_t, c, rec), priority="high",
                                tags="chart_with_upwards_trend", actions=reminders.actions(c.notifier, rid))
                if c.notifier.enabled:                      # no buttons without alerts: nothing to answer
                    reminders.record_sent(rid, {
                        "strategy": spec.id, "timeframe": g.value, "side": str(row["decision"]),
                        "entry": float(row["entry"]), "stop": float(row["stop"]), "target": float(row["target"]),
                        "candle_closed_at": (last_t + pd.Timedelta(seconds=g.seconds)).isoformat()},
                        now, reminders_folder)
                sent.append(key)
            if alerts_cfg.get("setting_up", True) and row["decision"] == Decision.NO_TRADE.value:
                f = forming(spec, g, df, c)
                if f and f[0] not in seen:
                    seen.append(f[0])
                    c.notifier.send(f[1], f[2], tags="hourglass")
                    sent.append(f[0])
    rows.sort(key=lambda r: ({"ready": 0, "proving": 1, "benched": 2}[r["status"]], -(r["pnl"] or 0)))
    out = {"updated": now.isoformat(), "start": cfg["start"], "rows": rows, "alerts_sent": sent,
           "note": "Pretend trades on live gold candles from the start date, same costs and risk rules for all. "
                   "Past results only; nothing here is a promise."}
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_text(json.dumps(out, default=str))
    alerted.write_text(json.dumps(seen[-1000:]))
    log.info("league_pass", strategies=len(rows), alerts=len(sent), ready=sum(r["status"] == "ready" for r in rows))
    return {"strategies": len(rows), "alerts": len(sent)}


def latest_snapshot(path: Path = SNAPSHOT) -> dict[str, Any]:
    try:
        return dict(json.loads(path.read_text()))
    except (OSError, ValueError):
        return {}
