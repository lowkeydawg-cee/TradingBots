"""Proofs for the measurement and reliability pass (2026-12-07).

- stale data is distinguished from "no setup";
- a two-hour gap creates DATA_UNAVAILABLE;
- strict SMC is unchanged, balanced SMC is a separate version;
- the benchmark runs under identical cost assumptions;
- a restart duplicates neither processing nor demo orders;
- one missing provider does not create a false NO_TRADE;
- the referee never picks an in-sample winner;
- a Claude failure does not stop deterministic monitoring.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import pytest
from sqlalchemy import func, select

from app.backtesting import attribution, compare, measurement, referee
from app.backtesting.engine import Costs
from app.domain.enums import DataStatus, DecisionState, Granularity, WorkerStatus
from app.domain.models import LLMCallRow, OrderRow
from app.llm.client import LLMClient, Purpose, validate
from app.market_data import quality_service
from app.market_data.base import CsvProvider, MarketDataProvider, resample
from app.market_data.synthetic import synthetic_candles
from app.storage.database import session_scope
from app.storage.reliability import Jobs, WorkerState
from app.strategy import catalog
from app.strategy.smc import strategy as smc
from app.workers import market_worker, signal_worker
from app.workers.supervisor import Supervisor, backoff_seconds
from tests.integration.test_flow_and_api import _approved_cut

G = Granularity
WED = "2026-12-02 10:00"          # a Wednesday morning: the gold market is open


def _h1(n: int = 600, end: str = WED) -> pd.DataFrame:
    return synthetic_candles(n, G.H1, seed=3, end=end)


def _fresh_now(df: pd.DataFrame, g: Granularity) -> datetime:
    return (df.index[-1] + timedelta(seconds=g.seconds, minutes=5)).to_pydatetime()


# --- data quality ----------------------------------------------------------------------------------------------
def test_market_hours() -> None:
    assert quality_service.market_open(datetime(2026, 12, 2, 15, tzinfo=UTC))           # Wednesday
    assert not quality_service.market_open(datetime(2026, 12, 5, 12, tzinfo=UTC))       # Saturday
    assert not quality_service.market_open(datetime(2026, 12, 2, 22, 30, tzinfo=UTC))   # daily break (17-18 NY)
    fri, mon = datetime(2026, 12, 4, 21, tzinfo=UTC), datetime(2026, 12, 7, 0, tzinfo=UTC)
    # Friday 21:00-22:00 UTC (16-17 New York) and Sunday 23:00-24:00 UTC (18-19 New York)
    assert quality_service.open_hours_between(fri, mon) == pytest.approx(2.0)


def test_stale_data_is_not_no_setup() -> None:
    df = _h1()
    fresh = quality_service.evaluate(df, G.H1, None, "csv", None, True, _fresh_now(df, G.H1))
    assert fresh.status == DataStatus.OK.value and fresh.usable
    old = quality_service.evaluate(df, G.H1, None, "csv", None, True, _fresh_now(df, G.H1) + timedelta(hours=5))
    assert old.status == DataStatus.STALE.value and not old.usable and "open-market hours" in old.problems[0]


def test_two_hour_gap_is_data_unavailable_but_one_hour_is_not() -> None:
    df = _h1()
    now = _fresh_now(df, G.H1)
    one = df.drop(df.index[-4])
    q1 = quality_service.evaluate(one, G.H1, None, "csv", None, True, now)
    assert q1.status == DataStatus.OK.value and q1.missing_candles == 1
    two = df.drop(df.index[-5:-3])
    q2 = quality_service.evaluate(two, G.H1, None, "csv", None, True, now)
    assert q2.status == DataStatus.UNAVAILABLE.value and q2.missing_candles == 2
    assert any("2-hour gap" in p for p in q2.problems)


def test_single_source_mode_message_and_no_paper() -> None:
    df = _h1()
    q = quality_service.evaluate(df, G.H1, None, "yahoo", None, True, _fresh_now(df, G.H1))
    assert q.single_source and not q.paper_execution_allowed
    assert q.message == "Single-source mode: research only. Paper execution disabled."


def test_stale_and_fresh_states_through_the_worker(candles, make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path, now, q = _approved_cut(candles, make_container, tmp_path)
    c = make_container(provider=CsvProvider(path, 0.35, G.D), TRADING_MODE="paper", DEMO_TRADING="true",
                       TRADING_ENABLED=True)
    market_worker.run_once(c)
    late = signal_worker.run_once(c, now + timedelta(days=20), q, assumed=False)
    assert late["state"] == DecisionState.DATA_STALE.value and late["decision"] is None
    ok = signal_worker.run_once(c, now, q, assumed=False)
    assert ok["state"] == DecisionState.CANDIDATE_TRADE.value      # fresh data, setup found, single source
    assert ok["state"] not in (DecisionState.DATA_STALE.value, DecisionState.NO_TRADE_SETUP.value)


# --- one missing provider ----------------------------------------------------------------------------------------
class Broken(MarketDataProvider):
    name = "broken"

    def candles(self, granularity: Granularity, count: int) -> pd.DataFrame:
        raise ConnectionError("provider down")

    def quote(self):  # type: ignore[no-untyped-def]
        raise ConnectionError("provider down")


def test_missing_primary_provider_is_data_unavailable_not_no_trade(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container(provider=Broken(), TRADING_MODE="paper", DEMO_TRADING="true", TRADING_ENABLED=True)
    for _ in range(3):
        assert market_worker.run_once(c)["stored"] == 0
    out = signal_worker.run_once(c)
    assert out["state"] == DecisionState.DATA_UNAVAILABLE.value and out["decision"] is None
    assert any("no candles" in p or "failed 3 times" in p for p in out["problems"])


def test_missing_second_provider_degrades_to_research_only(candles, make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path, now, q = _approved_cut(candles, make_container, tmp_path)
    c = make_container(provider=CsvProvider(path, 0.35, G.D), secondary=Broken(), TRADING_MODE="paper",
                       DEMO_TRADING="true", TRADING_ENABLED=True)
    for _ in range(3):
        market_worker.run_once(c)
    out = signal_worker.run_once(c, now, q, assumed=False)
    assert out["state"] == DecisionState.CANDIDATE_TRADE.value and out["order"] is None
    assert out["single_source"] is True and out["data_status"] in ("DEGRADED", "MARKET_CLOSED")


def test_sources_that_disagree_block_the_decision(candles, make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path, now, q = _approved_cut(candles, make_container, tmp_path)
    far = pd.read_csv(path)
    for k in ("open", "high", "low", "close"):
        far[k] = far[k] * 1.10
    bad = tmp_path / "far.csv"
    far.to_csv(bad, index=False)
    c = make_container(provider=CsvProvider(path, 0.35, G.D), secondary=CsvProvider(bad, 0.35, G.D),
                       TRADING_MODE="paper", DEMO_TRADING="true", TRADING_ENABLED=True)
    market_worker.run_once(c)
    out = signal_worker.run_once(c, now, q, assumed=False)
    assert out["state"] == DecisionState.DATA_UNAVAILABLE.value
    assert any("disagree" in p for p in out["problems"])


# --- strategy versions ---------------------------------------------------------------------------------------------
def _hash(dec: pd.DataFrame) -> str:
    cols = dec[["decision", "entry", "stop", "target", "reasons"]].round(6).astype(str).to_csv(lineterminator="\n")
    return hashlib.sha256(cols.encode()).hexdigest()[:16]


RELAXED = smc.SMCParams(require_discount=False, sessions=("asia", "london", "new_york"))


@pytest.mark.parametrize(("seed", "params", "trades", "digest"), [
    (1, smc.SMCParams(), 0, "735f20be00e99133"),
    (1, RELAXED, 8, "0fa09edb8ab39867"),
    (4, RELAXED, 2, "a42e82c148706f01"),
])
def test_strict_smc_is_unchanged(seed: int, params: smc.SMCParams, trades: int, digest: str) -> None:
    """Decisions recorded before the attribution and balanced work was added (commit eb2edce rules)."""
    df = synthetic_candles(3000, G.H1, seed)
    htf = resample(df, G.H4)
    for attr in (False, True):
        dec, _ = smc.analyze(df, htf, G.H1, G.H4, params, None, detail_for="none", attribution=attr)
        assert int((dec["decision"] != "NO_TRADE").sum()) == trades
        assert _hash(dec) == digest


def test_balanced_smc_is_a_separate_version() -> None:
    specs = {s.id: s for s in catalog.all_strategies()}
    strict, bal = specs["smc_strict_v1"], specs["smc_balanced_v1"]
    assert strict.params == smc.SMCParams() and strict.candidates == [smc.SMCParams()]
    assert bal.params != strict.params and bal.params.retest_mode == "any_touch"
    assert bal.info["version"] == "1.0.0" and "relaxations" in bal.info["description"]
    assert strict.info.get("renamed_from", "").startswith("smc_liquidity")
    df = synthetic_candles(3000, G.H1, 4)
    dec, _ = smc.analyze(df, resample(df, G.H4), G.H1, G.H4, bal.params, None, detail_for="trades",
                         strategy_id=bal.id)
    assert all(p.strategy == "smc_balanced_v1" for p in _)


def test_benchmark_uses_identical_costs_and_dates(monkeypatch: pytest.MonkeyPatch, make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    seen: list[tuple[str, Costs]] = []
    real = compare.run_backtest

    def spy(df, g, limits, instrument, p, costs, balance, decisions):  # type: ignore[no-untyped-def]
        seen.append((type(p).__name__, costs))
        return real(df, g, limits, instrument, p, costs, balance, decisions=decisions)
    monkeypatch.setattr(compare, "run_backtest", spy)
    df = synthetic_candles(1400, G.H1, 2)
    rep = measurement.three_way(df, G.H1, c.limits, c.instrument, None, ids=catalog.MEASURED)
    assert [s["id"] for s in rep["strategies"]] == list(catalog.MEASURED)
    base = {k for _, k in seen if k.spread_usd == Costs().spread_usd}
    assert base == {Costs()}                                   # every normal run used the same costs
    assert {k for _, k in seen} == {Costs(), Costs().scaled(2.0)}
    assert {"SMCParams", "BenchmarkParams"} <= {n for n, _ in seen}
    assert len({str(s["out_of_sample"].get("start")) for s in rep["strategies"]}) == 1   # one test period for all


# --- attribution --------------------------------------------------------------------------------------------------
def test_attribution_uses_the_vocabulary_and_separates_data_problems(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    df = synthetic_candles(1500, G.H1, 4)
    df = df.drop(df.index[900:903])                          # a 3-hour hole in the history
    rep = attribution.run(df, G.H1, c.limits, c.instrument)
    assert {s["id"] for s in rep["strategies"]} == {s.id for s in catalog.all_strategies()}
    for s in rep["strategies"]:
        assert "error" not in s, s.get("error")
        assert set(s["first_reason_all_candles"]) == set(attribution.REASONS)
        assert s["rejected"] + s["approved"] + s["pending_on_newest_candle"] == s["candidate_setups"]
    strict = next(s for s in rep["strategies"] if s["id"] == "smc_strict_v1")
    assert strict["first_reason_all_candles"]["missing_data"]["count"] > 0       # the hole is not "no setup"
    assert strict["first_reason_all_candles"]["insufficient_history"]["count"] > 0
    csv = attribution.to_csv(rep)
    assert csv.count("\n") == 1 + len(rep["strategies"]) * len(attribution.REASONS)
    daily = attribution.run(synthetic_candles(800, G.D, 2), G.D, c.limits, c.instrument)
    assert not any(s["id"].startswith("smc_") for s in daily["strategies"])   # no timeframe above daily


# --- restart safety -------------------------------------------------------------------------------------------------
def test_restart_duplicates_neither_processing_nor_orders(candles, make_container, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path, now, q = _approved_cut(candles, make_container, tmp_path)
    c = make_container(provider=CsvProvider(path, 0.35, G.D), secondary=CsvProvider(path, 0.35, G.D),
                       TRADING_MODE="paper", DEMO_TRADING="true", TRADING_ENABLED=True)
    calls: list[str] = []

    def sig(cc):  # type: ignore[no-untyped-def]
        calls.append("analyzed")
        return signal_worker.run_once(cc, now, q, assumed=False)
    steps = [("market", market_worker.run_once), ("signal", sig)]
    first = Supervisor(c, steps, now_fn=lambda: now)
    assert first.start()["recovering"] is False
    out = first.one_pass()
    assert out["signal"]["state"] == DecisionState.PAPER_TRADE_APPROVED.value
    # crash: no stop() -> the next start is a recovery
    second = Supervisor(c, steps, now_fn=lambda: now)
    info = second.start()
    assert info["recovering"] is True and info["resume_from"] is not None
    with session_scope(c.sessions) as s:
        assert WorkerState(s).get().status == WorkerStatus.RECOVERING.value  # type: ignore[union-attr]
    again = second.one_pass()
    assert again["signal"]["status"] == "already processed" and calls == ["analyzed"]
    assert again["worker_status"] == WorkerStatus.RUNNING.value
    with session_scope(c.sessions) as s:
        assert s.scalar(select(func.count()).select_from(OrderRow)) == 1
        assert Jobs(s).done(f"signal:D:{pd.Timestamp(c.candles.load(G.D).index[-1]).isoformat()}")
    second.stop()
    with session_scope(c.sessions) as s:
        assert WorkerState(s).get().status == WorkerStatus.STOPPED.value  # type: ignore[union-attr]
    assert Supervisor(c, steps, now_fn=lambda: now).start()["recovering"] is False


def test_backoff_is_exponential_and_bounded() -> None:
    assert [backoff_seconds(k) for k in range(5)] == [0, 60, 120, 240, 480]
    assert backoff_seconds(50) == 1800


def test_stale_data_pauses_the_worker(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    sup = Supervisor(c, [("market", market_worker.run_once), ("signal", signal_worker.run_once)])
    sup.start()
    out = sup.one_pass()             # synthetic candles end in January 2026: stale now
    assert out["signal"]["state"] == DecisionState.DATA_STALE.value
    assert out["worker_status"] == WorkerStatus.PAUSED_STALE_DATA.value


# --- referee --------------------------------------------------------------------------------------------------------
def _strategy(sid: str, train_e: float, oos_e: float, trades: int, months_up: int = 6) -> dict[str, Any]:
    months = {f"2026-{m:02d}": {"trades": 5, "pnl": 10.0 if m <= months_up else -5.0} for m in range(1, 9)}
    oos = {"trades": trades, "expectancy_r": oos_e, "profit_factor": 1.5 if oos_e > 0 else 0.7,
           "max_drawdown_pct": 0.06, "largest_loss_r": -1.1, "max_consecutive_losses": 4, "expectancy_usd": 5.0,
           "total_pnl": oos_e * trades * 50, "by_month": months,
           "by_volatility": {"low": {"trades": 10, "pnl": 5.0}, "normal": {"trades": 10, "pnl": 8.0},
                             "high": {"trades": 10, "pnl": -2.0}}}
    return {"id": sid, "version": "1.0.0", "training": {"expectancy_r": train_e},
            "validation": {"expectancy_r": train_e},
            "out_of_sample": oos, "out_of_sample_double_costs": {"expectancy_r": oos_e - 0.05, "total_pnl": 1.0},
            "walk_forward": {"folds": [{"trades": 9, "pnl": 3.0}, {"trades": 9, "pnl": 4.0},
                                       {"trades": 8, "pnl": -1.0}], "expectancy_r": oos_e},
            "lookahead_check": "passed", "data_gap_share": 0.0}


def test_referee_never_picks_an_in_sample_winner() -> None:
    star = _strategy("in_sample_star", train_e=1.5, oos_e=-0.2, trades=40)       # brilliant on seen data only
    plain = _strategy("plain", train_e=0.1, oos_e=0.3, trades=35)
    ref = referee.judge({"granularity": "H1", "strategies": [star, plain]})
    v = {s["id"]: s for s in ref["strategies"]}
    assert v["in_sample_star"]["verdict"] == referee.REJECTED and v["plain"]["verdict"] == referee.PASS
    assert ref["outcome"] == "plain"
    only_star = referee.judge({"granularity": "H1", "strategies": [star]})
    assert only_star["outcome"] == referee.NO_WINNER


def test_referee_rejection_rules() -> None:
    few = _strategy("few", 0.5, 0.5, trades=12)
    shaky = _strategy("shaky", 0.5, 0.5, trades=40, months_up=2)
    costly = _strategy("costly", 0.5, 0.04, trades=40)
    costly["out_of_sample_double_costs"]["expectancy_r"] = -0.1
    peek = _strategy("peek", 0.5, 0.5, trades=40)
    peek["lookahead_check"] = "FAILED"
    ref = referee.judge({"strategies": [few, shaky, costly, peek]})
    why = {s["id"]: " ".join(s["reasons"]) for s in ref["strategies"]}
    assert "too few trades" in why["few"] and "unstable across months" in why["shaky"]
    assert "doubled spread" in why["costly"] and "look-ahead" in why["peek"]
    assert ref["outcome"] == referee.NO_WINNER


# --- Claude ---------------------------------------------------------------------------------------------------------
def _cfg() -> dict[str, Any]:
    import yaml
    return dict(yaml.safe_load(open(quality_service.ROOT / "config" / "llm.yaml").read()))


def test_claude_failure_never_changes_the_verdict_or_stops_monitoring(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()

    def down(*_: Any) -> tuple[str, int, int]:
        raise TimeoutError("api unreachable")
    llm = LLMClient(c.sessions, down, _cfg())
    ref = referee.judge({"strategies": [_strategy("plain", 0.1, 0.3, 35)]})
    out = referee.explain(ref, llm)
    assert out["outcome"] == ref["outcome"] and out["strategies"] == ref["strategies"]
    assert out["explanation"]["ok"] is False and out["explanation"]["reason"] == "error"
    # a step that needs Claude fails; the deterministic steps still run in the same pass
    ran: list[str] = []

    def claude_step(cc):  # type: ignore[no-untyped-def]
        raise RuntimeError("Claude unavailable")

    def monitor(cc):  # type: ignore[no-untyped-def]
        ran.append("monitoring")
        return {"ok": True}
    sup = Supervisor(c, [("weekly_report", claude_step), ("market", market_worker.run_once), ("monitoring", monitor)])
    sup.start()
    res = sup.one_pass()
    assert res["weekly_report"] == {"error": "RuntimeError"} and res["market"]["stored"] > 0 and ran == ["monitoring"]
    with session_scope(c.sessions) as s:
        row = s.scalars(select(LLMCallRow)).one()
        assert row.validation == "error" and row.model == "claude-opus-5-5" and row.prompt_version


def test_claude_is_rate_limited_and_validated(make_container) -> None:  # type: ignore[no-untyped-def]
    c = make_container()
    llm = LLMClient(c.sessions, lambda *a: ("NO WINNER. Nothing passed.", 1200, 300), _cfg())
    first = llm.ask(Purpose.VERSION_COMPARISON, "x", must_mention="NO WINNER")
    assert first.ok and first.text.startswith("NO WINNER")
    second = llm.ask(Purpose.VERSION_COMPARISON, "x", must_mention="NO WINNER")
    assert not second.ok and "less than" in second.reason
    none = LLMClient(c.sessions, None, _cfg()).ask(Purpose.WEEKLY_REPORT, "x")
    assert not none.ok and "no model" in none.reason
    with session_scope(c.sessions) as s:
        row = s.scalars(select(LLMCallRow).where(LLMCallRow.ok.is_(True))).one()
        assert row.input_tokens == 1200 and row.cost_usd == pytest.approx(1200 * 4 / 1e6 + 300 * 20 / 1e6)
    assert validate("This is risk-free money") == "forbidden claim"
    assert validate("PASS", must_mention="NO WINNER").startswith("does not state")
