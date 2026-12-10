"""Shared fixtures. Tests never read .env, never touch the network, and use SQLite unless TEST_DATABASE_URL is set."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from app.container import Container, build
from app.domain.enums import Granularity
from app.domain.schemas import Quote
from app.market_data.synthetic import synthetic_candles, write_csv
from app.risk.news_blackout import NewsBlackout
from app.settings import Settings
from app.storage.database import _engines

ENV_KEYS = ["TRADING_MODE", "DEMO_TRADING", "TRADING_ENABLED", "DATABASE_URL", "MARKET_DATA_SOURCE", "MARKET_DATA_CSV",
            "EXECUTOR", "GRANULARITY", "OANDA_PRACTICE_API_URL", "OANDA_DEMO_TOKEN", "OANDA_DEMO_ACCOUNT_ID",
            "GOLD_APP_PASSWORD", "NTFY_TOPIC", "NTFY_SERVER", "SIBLING_ENV", "WATCH_ONLY", "ANTHROPIC_API_KEY",
            "SECONDARY_MARKET_DATA_SOURCE", "SECONDARY_MARKET_DATA_CSV", "TWELVEDATA_API_KEY",
            "REFERENCE_SOURCES", "ALPHAVANTAGE_API_KEY", "SENTIMENT_SOURCES", "REDDIT_CLIENT_ID",
            "REDDIT_CLIENT_SECRET"]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(autouse=True)
def _no_paper_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    """config/data_quality.yaml holds paper entries until the timeframe evaluation is done. Tests of the order path
    switch the hold off; test_timeframe_experiment.py proves the hold itself."""
    from app.market_data import quality_service
    monkeypatch.setattr(quality_service, "HOLD_ENABLED", False)
    from app.workers import signal_worker
    monkeypatch.setattr(signal_worker, "AGREEMENT_GATE", False)


@pytest.fixture(autouse=True)
def _private_request_ledger(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Tests never count against the machine-wide Twelve Data budget a running worker uses."""
    from app.market_data import twelvedata_adapter
    monkeypatch.setattr(twelvedata_adapter, "SHARED_LEDGER", tmp_path / "twelvedata_budget.json")


@pytest.fixture
def make_settings(tmp_path: Path) -> Callable[..., Settings]:
    def _make(**kw: Any) -> Settings:
        base: dict[str, Any] = {"DATABASE_URL": os.environ.get("TEST_DATABASE_URL")
                                or f"sqlite:///{tmp_path / 'gold.db'}", "LOG_JSON": False,
                                "SIBLING_ENV": str(tmp_path / "no-sibling.env")}
        base.update(kw)
        return Settings(_env_file=None, **base)  # type: ignore[call-arg]
    return _make


@pytest.fixture
def candles() -> pd.DataFrame:
    return synthetic_candles(1200, Granularity.D, seed=7)


@pytest.fixture
def csv_path(tmp_path: Path, candles: pd.DataFrame) -> Path:
    p = tmp_path / "gold.csv"
    write_csv(candles, str(p))
    return p


def _reset_db(url: str) -> None:
    if url.startswith("postgresql"):
        from app.domain.models import Base
        from app.storage.database import get_engine
        Base.metadata.drop_all(get_engine(url))


@pytest.fixture
def make_container(make_settings: Callable[..., Settings], csv_path: Path) -> Iterator[Callable[..., Container]]:
    made: list[Container] = []

    def _make(provider: Any = None, secondary: Any = None, **kw: Any) -> Container:
        s = make_settings(MARKET_DATA_SOURCE="csv", MARKET_DATA_CSV=str(csv_path), GRANULARITY="D", **kw)
        _reset_db(s.database_url)
        c = build(s, provider=provider, create_tables=True, secondary=secondary)
        c.blackout.recurring, c.blackout.events = [], []          # tests opt in to blackouts explicitly
        made.append(c)
        return c

    yield _make
    for c in made:
        _reset_db(c.settings.database_url)
    for e in _engines.values():
        e.dispose()
    _engines.clear()


def quote_at(df: pd.DataFrame, now: datetime, spread: float = 0.30) -> Quote:
    last = float(df["close"].iloc[-1])
    return Quote(time=now, bid=last - spread / 2, ask=last + spread / 2)


@pytest.fixture
def empty_blackout() -> NewsBlackout:
    return NewsBlackout([], [])
