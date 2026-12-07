"""End to end: candles -> agents -> risk -> demo order -> monitoring, and the HTTP API on top."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.domain.enums import Decision, Granularity
from app.main import create_app
from app.market_data.base import CsvProvider
from app.market_data.synthetic import write_csv
from app.workers import market_worker, monitoring_worker, signal_worker
from tests.conftest import quote_at


def _approved_cut(candles: pd.DataFrame, make_container, tmp_path: Path):  # type: ignore[no-untyped-def]
    """Finds the first candle on which the full pipeline proposes a trade that the risk engine approves."""
    probe = make_container(TRADING_MODE="paper", DEMO_TRADING="true", TRADING_ENABLED=True)
    g = Granularity.D
    for cut in range(probe.signals.params.warmup + 50, len(candles)):
        part = candles.iloc[:cut]
        now = (part.index[-1] + timedelta(seconds=g.seconds, minutes=5)).to_pydatetime()
        q = quote_at(part, now)
        p, ops = probe.signals.analyze(part, g, q, now)
        if p.decision is Decision.NO_TRADE:
            continue
        atr = next(o.facts.get("atr") for o in ops if o.agent == "strategy")
        ctx = signal_worker.risk_context(probe, now, q, False, p.data_time, float(atr))  # type: ignore[arg-type]
        if probe.risk.check(p, ctx).approved:
            path = tmp_path / f"cut{cut}.csv"
            write_csv(part, str(path))
            return path, now, q
    pytest.skip("synthetic data produced no approvable trade")


def test_single_source_paper_mode_is_research_only(candles, make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path, now, q = _approved_cut(candles, make_container, tmp_path)
    c = make_container(provider=CsvProvider(path, 0.35, Granularity.D), TRADING_MODE="paper", DEMO_TRADING="true",
                       TRADING_ENABLED=True)
    market_worker.run_once(c)
    out = signal_worker.run_once(c, now, q, assumed=False)
    assert out["decision"] in ("BUY", "SELL") and out["risk"]["approved"]
    assert out["state"] == "CANDIDATE_TRADE" and out["order"] is None and out["single_source"] is True
    assert c.executor.open_positions() == []  # type: ignore[union-attr]


def test_full_paper_flow(candles, make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path, now, q = _approved_cut(candles, make_container, tmp_path)
    c = make_container(provider=CsvProvider(path, 0.35, Granularity.D), TRADING_MODE="paper", DEMO_TRADING="true",
                       TRADING_ENABLED=True, secondary=CsvProvider(path, 0.35, Granularity.D))
    assert market_worker.run_once(c)["stored"] > 0
    out = signal_worker.run_once(c, now, q, assumed=False)
    assert out["decision"] in ("BUY", "SELL") and out["risk"]["approved"], out
    assert out["state"] == "PAPER_TRADE_APPROVED" and out["single_source"] is False
    assert out["order"]["status"] == "FILLED"
    assert len(c.executor.open_positions()) == 1  # type: ignore[union-attr]
    # the same candle is never decided (or traded) twice
    assert signal_worker.run_once(c, now, q, assumed=False)["status"] == "already decided"
    # monitoring marks and reconciles; flatten closes the demo position
    mon = monitoring_worker.run_once(c, now)
    assert mon["reconciliation_ok"]
    flat = monitoring_worker.flatten_paper(c, "test")
    assert len(flat["closed"]) == 1 and not c.executor.open_positions()  # type: ignore[union-attr]


def test_research_mode_decides_but_never_orders(candles, make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path, now, q = _approved_cut(candles, make_container, tmp_path)
    c = make_container(provider=CsvProvider(path, 0.35, Granularity.D))
    market_worker.run_once(c)
    out = signal_worker.run_once(c, now, q, assumed=False)
    assert out["order"] is None
    assert not out["risk"]["approved"] and any("research" in r for r in out["risk"]["reasons"])


def test_stale_data_gives_no_trade(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container(TRADING_MODE="paper", DEMO_TRADING="true", TRADING_ENABLED=True)
    market_worker.run_once(c)
    out = signal_worker.run_once(c)          # synthetic candles end in January 2026: far too old
    assert out["state"] == "DATA_STALE" and out["decision"] is None      # a data problem, not a NO_TRADE
    assert c.executor.open_positions() == []  # type: ignore[union-attr]


@pytest.fixture
def client(make_container):  # type: ignore[no-untyped-def]
    c = make_container()
    market_worker.run_once(c)
    with TestClient(create_app(c), client=("127.0.0.1", 50000),
                    headers={"X-Requested-With": "gold-app"}) as tc:
        yield tc


def test_api_endpoints(client: TestClient) -> None:
    h = client.get("/health").json()
    assert h["settings"]["mode"] == "research" and h["settings"]["orders_allowed"] is False
    assert h["live_trading"] == "disabled in Version 1"
    assert len(client.get("/market/candles?limit=10").json()) == 10
    assert client.get("/market/quote").status_code == 200
    run = client.post("/signals/run").json()
    assert run["status"] == "data" and run["state"] == "DATA_STALE"      # the test candles are months old
    assert h["data_quality"]["status"] == "STALE" and h["data_quality"]["single_source"] is True
    assert h["data_quality"]["message"] == "Single-source mode: research only. Paper execution disabled."
    assert client.get("/api/decision-states").json()["states"][0]["state"] == "DATA_STALE"
    assert client.get("/signals").status_code == 200       # nothing journaled: a data block is not a decision
    assert client.get("/trades/orders").json() == []
    assert client.get("/trades/positions").json() == []
    assert client.get("/reports/performance").status_code == 200
    assert client.get("/reports/safety").status_code == 200
    assert client.get("/reports/backtests").json() == []
    page = client.get("/")
    assert page.status_code == 200 and "XAU" in page.text


def test_flatten_endpoint_needs_confirm_and_paper(client: TestClient) -> None:
    assert client.post("/trades/flatten-paper").status_code in (400, 403, 409, 422)
    assert client.post("/trades/flatten-paper?confirm=true").status_code in (400, 403, 409)
