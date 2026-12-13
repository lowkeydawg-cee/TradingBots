"""The interactive dashboard: who may open it, and what its buttons can (and cannot) do."""

from __future__ import annotations

import base64

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.strategy import catalog
from app.workers import market_worker

LOCAL = ("127.0.0.1", 50000)
BUTTON = {"X-Requested-With": "gold-app"}


def basic(pw: str) -> dict[str, str]:
    return {"Authorization": "Basic " + base64.b64encode(f"saint:{pw}".encode()).decode()}


@pytest.fixture
def local(make_container):  # type: ignore[no-untyped-def]
    c = make_container()
    market_worker.run_once(c)
    with TestClient(create_app(c), client=LOCAL, headers=BUTTON) as tc:
        yield tc


def test_without_password_only_this_machine_gets_in(make_container) -> None:  # type: ignore[no-untyped-def]
    app = create_app(make_container())
    with TestClient(app, client=("100.64.0.9", 4000)) as remote:
        r = remote.get("/")
        assert r.status_code == 403 and "GOLD_APP_PASSWORD" in r.text
        assert remote.get("/api/overview").status_code == 403
        assert remote.get("/health").status_code == 200          # monitors may still check it is up
    with TestClient(app, client=LOCAL) as here:
        assert here.get("/").status_code == 200


def test_with_password_everyone_must_give_it(make_container) -> None:  # type: ignore[no-untyped-def]
    app = create_app(make_container(GOLD_APP_PASSWORD="open sesame"))
    with TestClient(app, client=("100.64.0.9", 4000)) as tc:
        r = tc.get("/api/overview")
        assert r.status_code == 401 and r.headers["WWW-Authenticate"].startswith("Basic")
        assert tc.get("/api/overview", headers=basic("wrong")).status_code == 401
        assert tc.get("/api/overview", headers=basic("open sesame")).status_code == 200
    with TestClient(app, client=LOCAL) as here:                  # the password applies on the laptop too
        assert here.get("/").status_code == 401


def test_buttons_need_the_dashboard_header(make_container) -> None:  # type: ignore[no-untyped-def]
    with TestClient(create_app(make_container()), client=LOCAL) as tc:
        assert tc.post("/api/control/pause").status_code == 403
        assert tc.post("/api/control/pause", headers=BUTTON).status_code == 200


def test_page_and_overview(local: TestClient) -> None:
    page = local.get("/")
    assert page.status_code == 200 and "XAU" in page.text and "/static/app.js" in page.text
    assert local.get("/static/app.js").status_code == 200
    o = local.get("/api/overview").json()
    assert o["settings"]["orders_allowed"] is False and o["controls"]["paused"] is False
    assert o["streak"]["limit"] == 4 and o["evidence"]["total"] == 5
    assert set(o["timeframes"]) >= {"M15", "H1", "H4", "D"}


def test_candles_and_analysis_are_advice_only(local: TestClient) -> None:
    d = local.get("/api/candles?limit=50").json()
    assert d["granularity"] == "D" and len(d["candles"]) == 50
    assert set(d["candles"][0]) == {"t", "o", "h", "l", "c"}
    assert local.get("/api/candles?granularity=W9").status_code == 400
    a = local.post("/api/analyze").json()
    assert a["advice_only"] is True and len(a["opinions"]) >= 5
    assert local.get("/trades/orders").json() == []                   # analysing never places an order


def test_backtest_and_robustness_from_the_page(local: TestClient) -> None:
    bt = local.post("/api/backtest?source=auto").json()
    assert bt["verdict"] and bt["metrics"]["trades"] >= 0 and bt["equity"]
    assert "not" in bt["note"].lower() or "no result" in bt["note"].lower()
    rb = local.post("/api/robustness?source=auto").json()
    assert rb["verdict"] in ("STURDY", "SHAKY", "FRAGILE") and len(rb["grid"]) == 48
    ev = local.get("/api/overview").json()["evidence"]["checks"]
    assert ev[0]["have"] == bt["verdict"] and ev[1]["have"] == rb["verdict"]


def test_pause_and_resume_are_logged(local: TestClient) -> None:
    assert local.post("/api/control/pause").json() == {"paused": True}
    o = local.get("/api/overview").json()
    assert o["controls"]["paused"] is True
    assert any(s["kind"] == "dashboard_pause" for s in o["safety"])
    assert local.post("/api/control/resume").json() == {"paused": False}
    assert local.post("/api/control/enable-trading").status_code == 404   # no button can switch trading on
    assert local.get("/api/equity").json()["points"] == []


def test_news_shows_calendar_events_and_each_recurring_window_once(local: TestClient, monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from datetime import UTC, datetime, timedelta

    from app.workers import news_worker
    cal = tmp_path / "calendar.csv"
    soon = (datetime.now(UTC) + timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    cal.write_text(f"time_utc,title,minutes_before,minutes_after\n{soon},CPI m/m,30,60\n")
    monkeypatch.setattr(news_worker, "CALENDAR", cal)
    names = [w["name"] for w in local.get("/api/overview").json()["news"]["upcoming"]]
    assert "CPI m/m" in names and len(names) == len(set(names))


def test_smc_view_and_strategy_comparison(local: TestClient, monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from app.api import routes_dashboard
    from app.backtesting import compare as comparison
    from app.domain.enums import Granularity
    from app.market_data.synthetic import synthetic_candles

    h1 = synthetic_candles(1600, Granularity.H1, seed=5)
    monkeypatch.setattr(routes_dashboard, "_candles", lambda c, g, source="auto", limit=5000: h1.tail(limit))
    monkeypatch.setattr(comparison, "VERSIONS_DIR", tmp_path)
    p = local.post("/api/smc?granularity=H1").json()["proposal"]
    assert p["decision"] in ("BUY", "SELL", "NO_TRADE") and p["advice_only"] and p["reason_codes"]
    assert p["strategy"] == "smc_strict_v1" and p["timeframe"] == "H1" and p["htf_timeframe"] == "H4"
    assert local.post("/api/smc?granularity=D").status_code == 400
    rep = local.post("/api/compare?granularity=H1&source=auto").json()
    assert [s["id"] for s in rep["strategies"]] == ["smc_strict_v1", "smc_balanced_v1", "ema_atr_benchmark_v1",
                                                    "ema_trend", "vol_breakout", "mean_reversion",
                                                    "asia_range_breakout_v1", "trend_pullback_v1",
                                                    "donchian_momentum_v1", "regime_reversion_v1",
                                                    "donchian_momentum_v2"]
    assert rep["verdict"] and rep["benchmark_buy_and_hold"]
    assert local.get("/api/compare/latest").json()["id"] == rep["id"]
    assert len(list(tmp_path.glob("*.json"))) == len(catalog.all_strategies())   # one version file per strategy


def test_context_and_experiment_endpoints(local) -> None:  # type: ignore[no-untyped-def]
    src = local.get("/api/sources").json()
    assert src["level"] is None and "never averaged" in src["rule"]
    assert local.get("/api/news").json()["items"] == []
    sent = local.get("/api/sentiment").json()
    assert sent["sample_size"] == 0 and "observational" in sent["note"]
    assert local.post("/api/sentiment/refresh").status_code == 400           # no source configured
    body = {"direction": "BUY", "timeframe": "H1", "entry_low": 99, "entry_high": 101, "stop": 95, "target": 110,
            "thesis": "Holding support after the data", "expires_at": "2099-01-01T00:00:00Z", "author": "Saint"}
    assert local.post("/api/ideas", json=body).status_code == 400            # more than 60 days ahead
    body["expires_at"] = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=2)).isoformat()
    r = local.post("/api/ideas", json=body)
    assert r.status_code == 200 and "never places" in r.json()["note"]
    assert local.post("/api/ideas", json={**body, "stop": 105}).status_code == 422
    ideas_ = local.get("/api/ideas").json()
    assert ideas_["ideas"][0]["outcome"] == "WAITING" and ideas_["performance"]["by_author"]
    assert "note" in local.get("/api/experiment").json()
