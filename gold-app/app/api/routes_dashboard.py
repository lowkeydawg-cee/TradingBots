"""JSON for the interactive dashboard. Buttons here can analyse, test and PAUSE, never enable trading:
the .env switches (TRADING_MODE, DEMO_TRADING, TRADING_ENABLED) can't be changed from a web page."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import container
from app.backtesting import compare as comparison
from app.backtesting import robustness
from app.backtesting.engine import Costs, run_backtest
from app.backtesting.metrics import as_jsonable, verdict
from app.container import Container
from app.domain.enums import Decision, Granularity
from app.domain.errors import GoldAppError
from app.reporting.evidence import finish_line
from app.reporting.performance_report import paper_performance
from app.reporting.trade_journal import journal, positions
from app.risk.news_blackout import NewsBlackout
from app.storage.database import session_scope
from app.storage.repositories import BacktestRepository, Controls, PositionRepository, SafetyLog
from app.strategy import league
from app.strategy.gold_breakout import NAME, BreakoutParams
from app.strategy.smc import strategy as smc_strategy
from app.workers import alive, news_worker, signal_worker

router = APIRouter(prefix="/api", tags=["dashboard"])
_heavy = threading.Lock()                       # one backtest or robustness run at a time
_cache: dict[tuple[str, str], tuple[float, pd.DataFrame]] = {}
CACHE_SECONDS = 300


def _candles(c: Container, g: Granularity, source: str = "auto", limit: int = 5000) -> pd.DataFrame:
    """Stored candles for the app's own timeframe; other timeframes and sources are downloaded (cached 5 min)."""
    if source == "stored":                      # everything the worker has archived (grows past Yahoo's limits)
        return c.candles.load(g, limit=limit)
    if source == "auto" and g is c.settings.granularity:
        df = c.candles.load(g, limit=limit)
        if len(df):
            return df
    key = (g.value, source)
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1].tail(limit)
    try:
        if source == "spot":
            from app.market_data.stooq_adapter import StooqSpotGold
            df = StooqSpotGold(c.instrument.assumed_spread_usd).candles(g, 100_000)
        elif source == "long" and hasattr(c.provider, "full_history"):
            df = c.provider.full_history(g)
        else:
            df = c.provider.candles(g, limit)
    except GoldAppError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, f"prices unavailable ({type(exc).__name__}); try again shortly") from exc
    _cache[key] = (time.time(), df)
    return df.tail(limit)


def _ts(value: Any) -> pd.Timestamp:
    """SQLite gives back naive times; everything here is UTC."""
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t


def _latest_state(c: Container) -> dict[str, Any] | None:
    from app.storage.reliability import DecisionStates
    with session_scope(c.sessions) as s:
        r = DecisionStates(s).last()
        return None if r is None else {"state": r.state, "checked_at": str(r.checked_at), "reasons": r.reasons[:3],
                                       "data_status": r.data_status}


def _gran(value: str | None, c: Container) -> Granularity:
    try:
        return Granularity(value) if value else c.settings.granularity
    except ValueError as exc:
        raise HTTPException(400, f"timeframe must be one of {[g.value for g in Granularity]}") from exc


def _next_windows(c: Container, now: datetime, days: int = 7) -> list[dict[str, str]]:
    """The coming week's windows, each recurring one (daily rollover...) only once, events always."""
    seen: set[str] = set()
    out = []
    for w in c.blackout.upcoming(now, 24 * days):
        if w.name in seen:
            continue
        seen.add(w.name)
        out.append({"name": w.name, "start": w.start.isoformat(), "end": w.end.isoformat()})
    return out[:10]


@router.get("/overview")
def overview(c: Container = Depends(container)) -> dict[str, Any]:
    g, now = c.settings.granularity, datetime.now(UTC)
    df = c.candles.load(g, limit=2)
    with session_scope(c.sessions) as s:
        paused = Controls(s).paused()
        streak, last_loss = PositionRepository(s).losing_streak()
        safety = [{"time": r.time.isoformat(), "kind": r.kind, "message": r.message} for r in SafetyLog(s).latest(8)]
    ctx = signal_worker.risk_context(c, now, None, True, None, None)
    pause_until = c.risk.streak_pause_until(ctx)
    fresh = NewsBlackout.from_files(c.settings.news_blackouts_config, news_worker.CALENDAR)   # the worker refreshes it
    c.blackout.recurring, c.blackout.events = fresh.recurring, fresh.events
    window = c.blackout.active(now)
    latest = journal(c.sessions, 1)
    return {
        "settings": c.settings.safe_summary(), "now": now.isoformat(),
        "worker_seen": (seen.isoformat() if (seen := alive.last_seen()) else None),
        "instrument": c.instrument.name,
        "last_candle": ({"time": df.index[-1].isoformat(), "close": float(df["close"].iloc[-1])} if len(df) else None),
        "controls": {"paused": paused, "kill_switch_env": not c.settings.trading_enabled,
                     "orders_possible": c.settings.orders_allowed and not paused and pause_until is None},
        "streak": {"losses_in_a_row": streak, "limit": c.limits.max_losing_streak,
                   "last_loss": last_loss.isoformat() if last_loss else None,
                   "paused_until": pause_until.isoformat() if pause_until else None},
        "today": {"pnl": round(ctx.pnl_today, 2), "trades": ctx.trades_today, "open_positions": ctx.open_positions,
                  "max_daily_loss": c.limits.max_daily_loss_usd, "max_trades": c.limits.max_trades_per_day},
        "news": {"active": window.name if window else None, "upcoming": _next_windows(c, now)},
        "latest_decision": latest[0] if latest else None,
        "latest_state": _latest_state(c),
        "performance": paper_performance(c.sessions, c.settings.paper_starting_balance),
        "evidence": finish_line(c.sessions),
        "alerts": {"enabled": c.notifier.enabled, "recent": [t for t, _ in c.notifier.sent[-5:]]},
        "safety": safety, "limits": c.limits.model_dump(),
        "timeframes": [x.value for x in Granularity],
    }


@router.get("/candles")
def candles(granularity: str | None = None, limit: int = Query(300, ge=20, le=5000),
            source: str = Query("auto", pattern="^(auto|long|spot)$"),
            c: Container = Depends(container)) -> dict[str, Any]:
    g = _gran(granularity, c)
    df = _candles(c, g, source, limit)
    marks: list[dict[str, Any]] = []
    if g is c.settings.granularity and len(df):
        start = df.index[0]
        for d in journal(c.sessions, 500):
            if d["decision"] != Decision.NO_TRADE.value and d["granularity"] == g.value \
                    and _ts(d["candle_close"]) >= start:
                marks.append({"time": d["candle_close"], "kind": d["decision"], "price": d["entry"],
                              "approved": d["risk_approved"]})
        for p in positions(c.sessions, 200):
            if _ts(p["opened_at"]) >= start:
                marks.append({"time": p["opened_at"], "kind": "ENTRY", "price": p["entry_price"], "side": p["side"]})
                if p.get("closed_at"):
                    marks.append({"time": p["closed_at"], "kind": "EXIT", "price": p["exit_price"],
                                  "pnl": p["realized_pnl"]})
    return {"granularity": g.value, "candles": [
        {"t": int(t.timestamp()), "o": round(float(r.open), 2), "h": round(float(r.high), 2),
         "l": round(float(r.low), 2), "c": round(float(r.close), 2)} for t, r in df.iterrows()], "marks": marks}


@router.post("/analyze")
def analyze(granularity: str | None = None, c: Container = Depends(container)) -> dict[str, Any]:
    """What the agents say about the newest closed candle on any timeframe. Advice only: nothing is journaled
    and no order is placed (the journal and orders follow the app's own timeframe only)."""
    g = _gran(granularity, c)
    df = _candles(c, g, "auto", c.signals.params.warmup + 120)
    quote, assumed = signal_worker.get_quote(c)
    now = datetime.now(UTC)
    p, ops = c.signals.analyze(df, g, quote, now)
    out: dict[str, Any] = {"proposal": p.model_dump(mode="json"), "opinions": [o.model_dump() for o in ops],
                           "advice_only": True}
    if c.signals.is_trade(p):
        atr = next((o.facts.get("atr") for o in ops if o.agent == "strategy"), None)
        last_close = (df.index[-1] + timedelta(seconds=g.seconds)).to_pydatetime()
        ctx = signal_worker.risk_context(c, now, quote, assumed, last_close, float(atr) if atr is not None else None)
        out["risk"] = c.risk.check(p, ctx).model_dump()
    return out


def _downsample(eq: pd.Series, n: int = 400) -> list[dict[str, Any]]:
    step = max(1, len(eq) // n)
    s = eq.iloc[::step]
    if len(eq) and s.index[-1] != eq.index[-1]:
        s = pd.concat([s, eq.iloc[-1:]])
    return [{"t": int(t.timestamp()), "v": round(float(v), 2)} for t, v in s.items()]


@router.post("/backtest")
def backtest(granularity: str | None = None, source: str = Query("long", pattern="^(auto|long|spot)$"),
             c: Container = Depends(container)) -> dict[str, Any]:
    g = _gran(granularity, c)
    if not _heavy.acquire(blocking=False):
        raise HTTPException(409, "a test is already running")
    try:
        df = _candles(c, g, source, 100_000)
        if len(df) < 300:
            raise HTTPException(400, f"only {len(df)} {g.value} candles: not enough to test")
        p = BreakoutParams()
        r = run_backtest(df, g, c.limits, c.instrument, p, Costs(), c.settings.paper_starting_balance)
        stress = run_backtest(df, g, c.limits, c.instrument, p, Costs().scaled(2), c.settings.paper_starting_balance)
        word, why = verdict(r.metrics)
        metrics = {**as_jsonable(r.metrics), "verdict": word, "source": source}
        with session_scope(c.sessions) as s:
            run_id = BacktestRepository(s).save(g, NAME, p.model_dump(), metrics, df.index[0].to_pydatetime(),
                                                df.index[-1].to_pydatetime())
        trades = r.trades.tail(60).astype({"signal_time": str, "entry_time": str, "exit_time": str})
        return {"id": run_id, "granularity": g.value, "source": source, "candles": len(df), "verdict": word,
                "why": why, "metrics": as_jsonable(r.metrics), "double_costs": as_jsonable(stress.metrics),
                "equity": _downsample(r.equity), "trades": trades.to_dict("records"),
                "note": "Past results only. No result here promises future profit."}
    finally:
        _heavy.release()


@router.post("/robustness")
def robustness_check(granularity: str | None = None, source: str = Query("long", pattern="^(auto|long|spot)$"),
                     c: Container = Depends(container)) -> dict[str, Any]:
    g = _gran(granularity, c)
    if not _heavy.acquire(blocking=False):
        raise HTTPException(409, "a test is already running")
    try:
        df = _candles(c, g, source, 100_000)
        if len(df) < 300:
            raise HTTPException(400, f"only {len(df)} {g.value} candles: not enough to test")
        rep = robustness.report(df, g, c.limits, c.instrument)
        with session_scope(c.sessions) as s:
            rep["id"] = BacktestRepository(s).save(g, "robustness", BreakoutParams().model_dump(),
                                                   {k: v for k, v in rep.items() if k != "grid"} | {"source": source},
                                                   df.index[0].to_pydatetime(), df.index[-1].to_pydatetime())
        return {"granularity": g.value, "source": source, "candles": len(df), **rep}
    finally:
        _heavy.release()


@router.get("/equity")
def equity(c: Container = Depends(container)) -> dict[str, Any]:
    with session_scope(c.sessions) as s:
        closed = PositionRepository(s).closed()
    bal, pts = c.settings.paper_starting_balance, []
    for p in closed:
        bal += p.realized_pnl
        pts.append({"t": int(p.closed_at.timestamp()) if p.closed_at else 0, "v": round(bal, 2)})
    return {"start": c.settings.paper_starting_balance, "points": pts}


@router.post("/control/{action}")
def control(action: str, c: Container = Depends(container)) -> dict[str, Any]:
    """Pause or resume NEW demo orders. Resume only lifts this switch: the .env kill switch, the losing-streak
    pause and every other risk rule still apply."""
    if action not in ("pause", "resume"):
        raise HTTPException(404, "use pause or resume")
    with session_scope(c.sessions) as s:
        Controls(s).set(Controls.PAUSE, "true" if action == "pause" else "false")
        SafetyLog(s).log("dashboard_" + action, f"new demo orders {'paused' if action == 'pause' else 'resumed'} "
                         "from the dashboard")
    c.notifier.send(f"Gold app: new orders {'paused' if action == 'pause' else 'resumed'}", "From the dashboard.")
    return {"paused": action == "pause"}


@router.post("/smc")
def smc_view(granularity: str = "H1", c: Container = Depends(container)) -> dict[str, Any]:
    """The Smart Money Concepts reading of the newest closed candle: a full proposal or NO TRADE with the reason
    codes. Advice only: it is never journaled and never reaches an order (only the live strategy does, and only
    through the risk engine)."""
    g = _gran(granularity, c)
    if g not in comparison.HTF or g is Granularity.D:
        raise HTTPException(400, "SMC needs an intraday timeframe: M15, H1 or H4")
    df = _candles(c, g, "auto", 5000)
    htf, hg = comparison.htf_for(df, g)
    prop = smc_strategy.latest(df, htf, g, hg, smc_strategy.SMCParams(), c.blackout)
    return as_jsonable({"proposal": prop.as_dict(), "candles": len(df),
                        "note": "Advice only. The deterministic risk engine makes every trading decision; "
                                "this view never places an order."})


@router.post("/compare")
def compare_strategies(granularity: str = "H1", source: str = Query("long", pattern="^(auto|long|stored)$"),
                       c: Container = Depends(container)) -> dict[str, Any]:
    """Every strategy on the same candles, costs, risk limits and news rules: training, validation and
    out-of-sample periods, walk-forward, acceptance rules and a buy-and-hold benchmark."""
    g = _gran(granularity, c)
    if not _heavy.acquire(blocking=False):
        raise HTTPException(409, "a test is already running")
    try:
        df = _candles(c, g, source, 100_000)
        if len(df) < 1200:
            raise HTTPException(400, f"only {len(df)} {g.value} candles: a fair comparison needs at least 1,200")
        rep = comparison.compare(df, g, c.limits, c.instrument, blackout=c.blackout, source=source)
        comparison.save_versions(rep, paper=_paper_summary(c))
        ok = [s["id"] for s in rep["strategies"] if s["acceptance"]["accepted"]]
        summary = {"verdict": "ACCEPTED: " + ", ".join(ok) if ok else "NONE ACCEPTED", "source": source}
        with session_scope(c.sessions) as s:
            rep["id"] = BacktestRepository(s).save(g, "compare", {}, as_jsonable(rep | summary),
                                                   df.index[0].to_pydatetime(), df.index[-1].to_pydatetime())
        return as_jsonable(rep | summary)
    finally:
        _heavy.release()


@router.get("/compare/latest")
def compare_latest(c: Container = Depends(container)) -> dict[str, Any]:
    with session_scope(c.sessions) as s:
        run = next((r for r in BacktestRepository(s).latest(50) if r.strategy == "compare"), None)
        return as_jsonable(dict(run.metrics) | {"id": run.id}) if run else {}


def _paper_summary(c: Container) -> dict[str, Any]:
    try:
        return {k: v for k, v in paper_performance(c.sessions, c.settings.paper_starting_balance).items()
                if k in ("closed_trades", "win_rate", "realized_pnl", "max_drawdown_usd")}
    except Exception:  # the comparison must not fail because the paper summary did
        return {}


@router.get("/league")
def league_table() -> dict[str, Any]:
    """The strategy league as the worker last computed it (every 5 minutes)."""
    return league.latest_snapshot() or {"rows": [], "note": "The worker fills this on its next pass."}
