"""FastAPI application: research and demo-only paper trading for gold (XAU_USD).

    uvicorn app.main:app --port 8600

Startup runs the safety checks first: TRADING_MODE=live, or paper without DEMO_TRADING=true, stops the process
before anything else happens.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.api import routes_health, routes_market, routes_reports, routes_signals, routes_trades
from app.api.deps import container
from app.container import Container, build
from app.logging_config import configure_logging, get_logger
from app.reporting.performance_report import paper_performance
from app.reporting.trade_journal import journal, positions, safety_events
from app.settings import ROOT, Settings, get_settings

templates = Jinja2Templates(directory=str(ROOT / "app" / "web" / "templates"))


def create_app(c: Container | None = None, settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "container", None) is None:
            s = settings or get_settings()
            configure_logging(s.log_level, s.log_json)
            app.state.container = build(s, create_tables=True)
        get_logger("api").info("started", **app.state.container.settings.safe_summary())
        yield
        app.state.container.provider.close()

    app = FastAPI(title="Gold research and demo trading", version="1.0.0", lifespan=lifespan,
                  description="XAU_USD only. Demo money only. Live trading is intentionally disabled in Version 1.")
    app.state.container = c
    for r in (routes_health, routes_market, routes_signals, routes_trades, routes_reports):
        app.include_router(r.router)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard(request: Request, c: Container = Depends(container)) -> Any:
        df = c.candles.load(c.settings.granularity, limit=120)
        return templates.TemplateResponse(request, "dashboard.html", {
            "s": c.settings.safe_summary(), "limits": c.limits.model_dump(),
            "decisions": journal(c.sessions, 20), "positions": positions(c.sessions, 20),
            "perf": paper_performance(c.sessions, c.settings.paper_starting_balance),
            "safety": safety_events(c.sessions, 10),
            "closes": [round(float(x), 2) for x in df["close"]],
            "last": float(df["close"].iloc[-1]) if len(df) else None,
            "last_time": df.index[-1].isoformat() if len(df) else None})

    return app


app = create_app()
