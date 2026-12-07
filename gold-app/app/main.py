"""FastAPI application: research and demo-only paper trading for gold (XAU_USD).

    uvicorn app.main:app --host :: --port 8010

Startup runs the safety checks first: TRADING_MODE=live, or paper without DEMO_TRADING=true, stops the process
before anything else happens. The dashboard at / is a live page: it reads the JSON API below and its buttons
call it. Without a password it only opens on this machine (see app/api/auth.py).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import (
    routes_context,
    routes_dashboard,
    routes_health,
    routes_market,
    routes_measure,
    routes_reports,
    routes_signals,
    routes_trades,
)
from app.api.auth import AuthMiddleware
from app.container import Container, build
from app.logging_config import configure_logging, get_logger
from app.settings import ROOT, Settings, get_settings

WEB = ROOT / "app" / "web"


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

    app = FastAPI(title="Gold research and demo trading", version="1.1.0", lifespan=lifespan,
                  description="XAU_USD only. Demo money only. Live trading is intentionally disabled in Version 1.")
    app.state.container = c

    def password() -> str:
        cont = getattr(app.state, "container", None)
        return cont.settings.dashboard_password.get_secret_value() if cont is not None else ""

    app.add_middleware(AuthMiddleware, password=password)
    for r in (routes_health, routes_market, routes_signals, routes_trades, routes_reports, routes_dashboard,
              routes_measure, routes_context):
        app.include_router(r.router)
    app.mount("/static", StaticFiles(directory=str(WEB / "static")), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(WEB / "static" / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
