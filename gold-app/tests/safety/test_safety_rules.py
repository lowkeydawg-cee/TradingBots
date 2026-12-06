"""One test per safety rule from the Version 1 brief. If any of these fails, nothing ships."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta

import pytest

from app.agents.reviewer_agent import ai_check, proposal_id
from app.container import build
from app.domain.enums import Decision, Granularity, Side, TradingMode
from app.domain.errors import LiveTradingDisabledError, OrderRejectedError, SafetyError
from app.domain.schemas import OrderRequest, Quote, TradeProposal, parse_ai_proposal
from app.execution.base import require_demo
from app.execution.idempotency import client_order_id
from app.logging_config import configure_logging, get_logger, scrub
from app.risk.news_blackout import NewsBlackout, Window
from app.risk.risk_engine import RiskContext, RiskEngine
from app.settings import validate_startup
from app.workers import monitoring_worker, signal_worker

NOW = datetime(2026, 3, 10, 14, 0, tzinfo=UTC)          # a Tuesday afternoon, outside the default windows
CLOSE = datetime(2026, 3, 10, 0, 0, tzinfo=UTC)


def proposal(decision: Decision = Decision.BUY, entry: float = 2000.0, stop: float = 1980.0,
             target: float = 2040.0, score: float = 0.6, data_time: datetime = CLOSE) -> TradeProposal:
    return TradeProposal(proposal_id=proposal_id(Granularity.D, data_time, "t"), granularity=Granularity.D,
                         decision=decision, entry=entry, stop_loss=stop, take_profit=target, score=score,
                         strategy="t", data_time=data_time)


def ctx(**kw: object) -> RiskContext:
    base: dict[str, object] = dict(now=NOW, mode=TradingMode.PAPER, demo_confirmed=True, trading_enabled=True,
                                   quote=Quote(time=NOW, bid=1999.85, ask=2000.15), quote_is_assumed=False,
                                   last_candle_close=CLOSE, granularity=Granularity.D, atr=15.0, open_positions=0,
                                   trades_today=0, pnl_today=0.0)
    base.update(kw)
    return RiskContext(**base)  # type: ignore[arg-type]


@pytest.fixture
def engine(make_container):  # type: ignore[no-untyped-def]
    c = make_container()
    return RiskEngine(c.limits, c.instrument, NewsBlackout([], []))


def test_baseline_proposal_is_approved(engine: RiskEngine) -> None:
    d = engine.check(proposal(), ctx())
    assert d.approved, d.reasons
    assert d.units >= 1 and d.risk_usd <= engine.limits.risk_per_trade_usd
    assert d.client_order_id == client_order_id(proposal())


# --- modes -----------------------------------------------------------------------------------------------------
def test_research_mode_is_the_default(make_settings) -> None:  # type: ignore[no-untyped-def]
    s = make_settings()
    assert s.mode is TradingMode.RESEARCH and not s.orders_allowed


def test_live_mode_is_rejected_with_the_exact_message(make_settings) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(LiveTradingDisabledError) as e:
        validate_startup(make_settings(TRADING_MODE="live"))
    assert str(e.value) == "Live trading is intentionally disabled in Version 1."


@pytest.mark.parametrize("value", ["", "True", "TRUE", "1", "yes", " true", "false"])
def test_paper_mode_refuses_to_start_without_exact_demo_true(make_settings, value: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SafetyError):
        validate_startup(make_settings(TRADING_MODE="paper", DEMO_TRADING=value))


def test_research_mode_builds_no_order_code(make_container) -> None:  # type: ignore[no-untyped-def]
    assert make_container().executor is None


def test_order_code_refuses_without_demo(make_settings) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SafetyError):
        require_demo(make_settings(TRADING_MODE="research"))


@pytest.mark.parametrize("url", ["https://api-fxtrade.oanda.com", "https://evil.example.com",
                                 "http://api-fxpractice.oanda.com.evil.com"])
def test_only_the_practice_host_is_accepted(make_settings, url: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SafetyError):
        validate_startup(make_settings(OANDA_PRACTICE_API_URL=url))


def test_no_withdraw_transfer_or_live_code_exists() -> None:
    import pathlib
    src = " ".join(p.read_text().lower() for p in pathlib.Path("app").rglob("*.py"))
    for word in ("withdraw(", "transfer(", "api-fxtrade", "def fund", "/v3/accounts/{}/transfers"):
        assert word not in src


# --- kill switch and limits ---------------------------------------------------------------------------------------
def test_kill_switch_blocks_new_orders(engine: RiskEngine) -> None:
    d = engine.check(proposal(), ctx(trading_enabled=False))
    assert not d.approved and any("kill switch" in r for r in d.reasons)


def test_kill_switch_still_allows_monitoring(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container(TRADING_MODE="paper", DEMO_TRADING="true", TRADING_ENABLED=False)
    out = monitoring_worker.run_once(c, NOW)
    assert "reconciliation_ok" in out


def test_executor_refuses_when_kill_switch_on(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container(TRADING_MODE="paper", DEMO_TRADING="true", TRADING_ENABLED=False)
    order = OrderRequest(client_order_id="gold-abcdef123456", proposal_id="p-1234567", side=Side.BUY, units=1,
                         expected_price=2000, stop_loss=1980, take_profit=2040)
    with pytest.raises(OrderRejectedError):
        c.executor.submit(order, Quote(time=NOW, bid=1999.9, ask=2000.1))  # type: ignore[union-attr]


@pytest.mark.parametrize("field,value,words", [
    ("pnl_today", -200.0, "daily loss"), ("pnl_today", -160.0, "one more full loss"),
    ("trades_today", 3, "trades today"), ("open_positions", 1, "position(s) open"),
    ("quote", None, "no price"), ("atr", None, "ATR unavailable"),
])
def test_limits_block_orders(engine: RiskEngine, field: str, value: object, words: str) -> None:
    d = engine.check(proposal(), ctx(**{field: value}))
    assert not d.approved and any(words in r for r in d.reasons), d.reasons


def test_wide_spread_is_rejected(engine: RiskEngine) -> None:
    d = engine.check(proposal(), ctx(quote=Quote(time=NOW, bid=1999.0, ask=2001.0)))
    assert not d.approved and any("spread" in r for r in d.reasons)


def test_stale_quote_is_rejected(engine: RiskEngine) -> None:
    old = Quote(time=NOW - timedelta(minutes=10), bid=1999.85, ask=2000.15)
    d = engine.check(proposal(), ctx(quote=old))
    assert not d.approved and any("stale" in r for r in d.reasons)


def test_stale_candles_are_rejected(engine: RiskEngine) -> None:
    d = engine.check(proposal(), ctx(now=NOW + timedelta(days=4), quote=Quote(time=NOW + timedelta(days=4),
                                                                               bid=1999.85, ask=2000.15)))
    assert not d.approved and any("bars old" in r for r in d.reasons)


def test_proposal_from_older_candle_is_rejected(engine: RiskEngine) -> None:
    d = engine.check(proposal(data_time=CLOSE - timedelta(days=1)), ctx())
    assert not d.approved and any("older candle" in r for r in d.reasons)


def test_news_blackout_blocks_orders(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    bo = NewsBlackout([], [Window("CPI", NOW - timedelta(minutes=5), NOW + timedelta(minutes=30))])
    d = RiskEngine(c.limits, c.instrument, bo).check(proposal(), ctx())
    assert not d.approved and any("news blackout" in r for r in d.reasons)


# --- the trade itself ----------------------------------------------------------------------------------------------
def test_order_without_stop_cannot_exist() -> None:
    with pytest.raises(ValueError):
        OrderRequest(client_order_id="gold-abcdef123456", proposal_id="p-1234567", side=Side.BUY, units=1,
                     expected_price=2000)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        TradeProposal(proposal_id="D-20260310-abc", granularity=Granularity.D, decision=Decision.BUY, entry=2000,
                      take_profit=2040, strategy="t", data_time=CLOSE)


def test_stop_on_wrong_side_is_rejected() -> None:
    with pytest.raises(ValueError):
        OrderRequest(client_order_id="gold-abcdef123456", proposal_id="p-1234567", side=Side.BUY, units=1,
                     expected_price=2000, stop_loss=2010)


@pytest.mark.parametrize("stop,target,words", [(1999.0, 2002.0, "ATR away"), (1900.0, 2200.0, "ATR away"),
                                               (1980.0, 2010.0, "reward/risk")])
def test_bad_stop_distance_or_reward_risk(engine: RiskEngine, stop: float, target: float, words: str) -> None:
    d = engine.check(proposal(stop=stop, target=target), ctx())
    assert not d.approved and any(words in r for r in d.reasons), d.reasons


def test_low_score_is_rejected(engine: RiskEngine) -> None:
    d = engine.check(proposal(score=0.1), ctx())
    assert not d.approved and any("score" in r for r in d.reasons)


def test_no_trade_is_never_approved(engine: RiskEngine) -> None:
    p = TradeProposal(proposal_id="D-20260310-abc", granularity=Granularity.D, decision=Decision.NO_TRADE,
                      strategy="t", data_time=CLOSE)
    assert not engine.check(p, ctx()).approved


# --- idempotency, reconciliation, flatten --------------------------------------------------------------------------
def test_client_order_id_is_deterministic() -> None:
    assert client_order_id(proposal()) == client_order_id(proposal())
    assert client_order_id(proposal()) != client_order_id(proposal(data_time=CLOSE - timedelta(days=1)))


def test_duplicate_order_is_refused(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container(TRADING_MODE="paper", DEMO_TRADING="true", TRADING_ENABLED=True)
    p = proposal()
    d = RiskEngine(c.limits, c.instrument, NewsBlackout([], [])).check(p, ctx())
    q = Quote(time=NOW, bid=1999.85, ask=2000.15)
    first = signal_worker.place(c, p.proposal_id, d, p, q)
    second = signal_worker.place(c, p.proposal_id, d, p, q)
    assert first["status"] == "FILLED"
    assert second["status"] == "REJECTED" and "duplicate" in second["reason"].lower()
    assert len(c.executor.open_positions()) == 1  # type: ignore[union-attr]


def test_flatten_is_paper_only(make_container) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SafetyError):
        monitoring_worker.flatten_paper(make_container())


def test_failed_reconciliation_blocks_new_orders(make_container) -> None:  # type: ignore[no-untyped-def]
    from app.storage.database import session_scope
    from app.storage.repositories import SafetyLog
    c = make_container(TRADING_MODE="paper", DEMO_TRADING="true", TRADING_ENABLED=True)
    with session_scope(c.sessions) as s:
        SafetyLog(s).log("reconciliation_failed", "test")
    assert signal_worker.reconciliation_failed(c)


# --- AI output and secrets -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["BUY gold now, it is going up!", "", "[1, 2]",
                                  '{"decision": "BUY", "entry": 2000}',
                                  json.dumps({**proposal().model_dump(mode="json"), "leverage": 50})])
def test_ai_free_text_or_invalid_json_never_becomes_a_trade(text: str) -> None:
    with pytest.raises(OrderRejectedError):
        parse_ai_proposal(text)


def test_ai_can_only_confirm_or_veto() -> None:
    p = proposal()
    assert ai_check(p, lambda _: p.model_dump_json()) == p
    assert ai_check(p, lambda _: "Looks great, buy!").decision is Decision.NO_TRADE
    changed = p.model_dump(mode="json") | {"take_profit": 2100.0}
    assert ai_check(p, lambda _: json.dumps(changed)).decision is Decision.NO_TRADE

    def broken(_: str) -> str:
        raise TimeoutError
    assert ai_check(p, broken).decision is Decision.NO_TRADE


def test_secrets_are_scrubbed_from_logs(capsys: pytest.CaptureFixture[str]) -> None:
    secret = "abc123-very-secret-token"
    assert secret not in json.dumps(scrub({"OANDA_DEMO_TOKEN": secret, "headers": {"Authorization": f"Bearer {secret}"},
                                           "url": f"postgresql://gold:{secret}@db/gold", "msg": f"?token={secret}"}))
    configure_logging("INFO", json=True)
    get_logger("t").info("calling", authorization=f"Bearer {secret}", password=secret)
    logging.getLogger("x").warning("Authorization: Bearer %s", secret)
    out = capsys.readouterr()
    assert secret not in out.out + out.err


def test_settings_never_print_the_token(make_settings) -> None:  # type: ignore[no-untyped-def]
    s = make_settings(OANDA_DEMO_TOKEN="super-secret-xyz", DATABASE_URL="postgresql+psycopg://u:pw123@h/db")
    shown = json.dumps(s.safe_summary()) + repr(s) + str(s)
    assert "super-secret-xyz" not in shown and "pw123" not in json.dumps(s.safe_summary())


def test_paper_build_with_oanda_executor_needs_credentials(make_settings) -> None:  # type: ignore[no-untyped-def]
    from app.domain.errors import ConfigurationError
    with pytest.raises(ConfigurationError):
        build(make_settings(TRADING_MODE="paper", DEMO_TRADING="true", EXECUTOR="oanda_practice"))


def test_oanda_never_rounds_a_fractional_size_up(make_settings) -> None:  # type: ignore[no-untyped-def]
    import httpx

    from app.domain.enums import OrderStatus
    from app.execution.oanda_practice_executor import OandaPracticeExecutor
    sent: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content))
        return httpx.Response(400, json={"errorMessage": "test"})
    s = make_settings(TRADING_MODE="paper", DEMO_TRADING="true", TRADING_ENABLED=True, EXECUTOR="oanda_practice",
                      OANDA_DEMO_TOKEN="t", OANDA_DEMO_ACCOUNT_ID="101-001-1-001")
    ex = OandaPracticeExecutor(s, None, client=httpx.Client(base_url="https://api-fxpractice.oanda.com",  # type: ignore[arg-type]
                                                             transport=httpx.MockTransport(handler)))
    q = Quote(time=NOW, bid=1999.85, ask=2000.15)
    small = OrderRequest(client_order_id="a" * 16, proposal_id="p", side=Side.BUY, units=0.6, expected_price=2000,
                         stop_loss=1900, take_profit=2200)
    res, _ = ex.submit(small, q)
    assert res.status is OrderStatus.REJECTED and "whole ounces" in (res.reason or "") and sent == []
    ex.submit(small.model_copy(update={"units": 2.75}), q)
    assert sent[0]["order"]["units"] == "2"
