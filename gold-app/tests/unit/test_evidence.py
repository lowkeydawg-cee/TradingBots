"""Proofs for stage 1 of the scientific-testing plan: cost scenarios, ambiguous bars, uncertainty ranges, the
evidence gate, the run registry and holdout lock, the rejection waterfall and raw data checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.backtesting import costs_model, evidence_gate, registry, uncertainty
from app.backtesting import experiment as ex
from app.backtesting.engine import Costs, run_backtest
from app.domain.enums import Decision, Granularity
from app.risk.limits import load_instrument, load_limits
from app.settings import ROOT
from tests.unit.test_timeframe_experiment import FAR, m5_market

LIMITS = load_limits(ROOT / "config" / "risk.yaml")
INST = load_instrument(ROOT / "config" / "instruments.yaml")
GATE = ex.load_config()["evidence_gate"]
GOOD_DQ = {"calendar_months": 24.0, "coverage": 0.99}


def _bars(rows: list[tuple[float, float, float, float]], start: str = "2026-12-01 10:00") -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(rows), freq="1h", tz="UTC")
    return pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close"]).assign(volume=1.0)


def _one_buy(df: pd.DataFrame, stop: float, target: float) -> pd.DataFrame:
    dec = pd.DataFrame({"decision": Decision.NO_TRADE.value, "entry": np.nan, "stop": np.nan, "target": np.nan,
                        "atr": np.nan}, index=df.index)
    dec.iloc[0] = [Decision.BUY.value, df["close"].iloc[0], stop, target, np.nan]
    return dec


class _Hold:
    max_hold_bars = 50


LOOSE = LIMITS.model_copy(update={"min_stop_atr": 0.0, "max_stop_atr": 1e9, "min_reward_risk": 0.0})


# --- engine: fills, ambiguity, spread widening -----------------------------------------------------------------
def test_entry_is_the_next_open_never_a_better_price_inside_the_bar() -> None:
    df = _bars([(100, 101, 99, 100), (100, 100.5, 90, 100.2), (100.2, 100.4, 100, 100.3), (100.3, 120, 100, 119)])
    r = run_backtest(df, Granularity.H1, LOOSE, INST, _Hold(), Costs(0.4, 0.1), decisions=_one_buy(df, 80, 115))
    t = r.trades.iloc[0]
    assert t["entry"] == pytest.approx(100 + 0.2 + 0.1)     # next open + half spread + slippage, not the bar's low
    assert t["entry_time"] > t["signal_time"]


def test_stop_and_target_in_one_bar_counts_the_stop_and_is_flagged() -> None:
    df = _bars([(100, 101, 99, 100), (100, 100.5, 99.5, 100), (100, 111, 94, 100), (100, 101, 99, 100)])
    r = run_backtest(df, Granularity.H1, LOOSE, INST, _Hold(), Costs(0.0, 0.0), decisions=_one_buy(df, 95, 110))
    t = r.trades.iloc[0]
    assert t["exit_reason"] == "STOP" and bool(t["ambiguous"]) is True
    clean = _bars([(100, 101, 99, 100), (100, 100.5, 99.5, 100), (100, 101, 94, 100), (100, 101, 99, 100)])
    r2 = run_backtest(clean, Granularity.H1, LOOSE, INST, _Hold(), Costs(0.0, 0.0),
                      decisions=_one_buy(clean, 95, 110))
    assert bool(r2.trades.iloc[0]["ambiguous"]) is False


def test_spread_widening_costs_more_and_must_match_the_candles() -> None:
    df = _bars([(100, 101, 99, 100), (100, 100.5, 99.5, 100), (100, 103, 99.8, 102), (102, 111, 101, 110)])
    dec = _one_buy(df, 95, 110)
    flat = run_backtest(df, Granularity.H1, LOOSE, INST, _Hold(), Costs(0.4, 0.0), decisions=dec)
    wide = run_backtest(df, Granularity.H1, LOOSE, INST, _Hold(), Costs(0.4, 0.0), decisions=dec,
                        spread_by_bar=np.full(len(df), 1.2))
    assert wide.trades["pnl"].sum() < flat.trades["pnl"].sum()
    with pytest.raises(ValueError):
        run_backtest(df, Granularity.H1, LOOSE, INST, _Hold(), Costs(), decisions=dec, spread_by_bar=np.ones(2))


def test_widening_schedule_and_entry_delay() -> None:
    idx = pd.date_range("2026-12-01 20:00", periods=6, freq="1h", tz="UTC")
    sp = costs_model.spread_by_bar(idx, 0.4, ex.load_config()["spread_widening"])
    assert sp[0] == pytest.approx(0.4)                     # 20:00 UTC: normal
    assert sp[1] == pytest.approx(1.0) and sp[2] == pytest.approx(1.0)   # rollover 21-22 UTC: x2.5
    assert sp[3] == pytest.approx(0.6)                     # 23:00 UTC Asia: x1.5
    dec = pd.DataFrame({"decision": [Decision.BUY.value] + [Decision.NO_TRADE.value] * 5}, index=idx)
    assert costs_model.delay(dec, 1)["decision"].tolist()[:2] == [Decision.NO_TRADE.value, Decision.BUY.value]
    cfg = ex.load_config()
    fast, slow = costs_model.scenario(cfg, "stressed", True), costs_model.scenario(cfg, "stressed", False)
    assert fast["spread_mult"] > slow["spread_mult"]
    assert fast["entry_delay_bars"] == slow["entry_delay_bars"] == 0        # cost stress never moves the timing
    assert costs_model.scenario(cfg, "entry_delay", True)["entry_delay_bars"] == 1
    assert costs_model.scenario(cfg, "entry_delay", False)["entry_delay_bars"] == 1  # all timeframes


# --- uncertainty ----------------------------------------------------------------------------------------------
def test_uncertainty_ranges_are_reproducible_and_sane() -> None:
    r = np.array([1.5, -1, -1, 2, -1, 0.5, 1.2, -1, 2.5, -1])
    a, b = uncertainty.bootstrap(r), uncertainty.bootstrap(r)
    assert a == b
    lo, hi = a["expectancy_range_r"]
    assert lo <= r.mean() <= hi
    mc = uncertainty.trade_order(r)
    assert mc["drawdown_r_p95"] >= mc["drawdown_r_median"] >= 0
    assert uncertainty.bootstrap([1, 2])["expectancy_range_r"] is None
    assert uncertainty.family_luck(0.1, 27) > uncertainty.family_luck(0.1, 1) == 0.1


# --- evidence gate ---------------------------------------------------------------------------------------------
def _res(n: int, e: float, stressed: float = 0.3, before: float = 0.5, evaluated: str = "out_of_sample",
         holdout: str = "fresh", look: str = "passed", **ev: Any) -> dict[str, Any]:
    period = {"trades": n, "expectancy_r": e, "largest_loss_r": -1.1, "max_drawdown_pct": 0.08, "top2_share": 0.2,
              "best_month_share": 0.3, **ev}
    return {evaluated: period, "evaluated_on": evaluated, "holdout_status": holdout, "lookahead_check": look,
            "scenarios": {"central": {"expectancy_r": e}, "stressed": {"expectancy_r": stressed, "trades": n},
                          "before_costs": {"expectancy_r": before}}}


def test_gate_labels() -> None:
    lab = lambda r, dq=GOOD_DQ: evidence_gate.label(r, dq, GATE)["label"]  # noqa: E731
    assert lab(_res(120, 0.3)) == "PROVISIONAL LEADER"
    assert lab(_res(120, 0.3), {"calendar_months": 2.3, "coverage": 0.96}) == "INCONCLUSIVE"
    assert lab(_res(120, 0.3), {"calendar_months": 24, "coverage": 0.8}) == "INCONCLUSIVE"
    assert lab(_res(12, 1.7)) == "EXPLORATORY"
    assert lab(_res(120, 0.3, look="FAILED at cut 900")) == "REJECTED"
    assert lab(_res(120, 0.3, look="not run")) == "INCONCLUSIVE"
    assert lab(_res(120, -0.05, before=0.2)) == "REJECTED"          # profitable only before costs
    assert lab(_res(120, 0.3, largest_loss_r=-3.5)) == "REJECTED"   # catastrophic single loss
    assert lab(_res(120, 0.3, max_drawdown_pct=0.25)) == "REJECTED"
    assert lab(_res(120, 0.3, stressed=-0.1)) == "FRAGILE"
    delayed = _res(120, 0.3)
    delayed["scenarios"]["entry_delay"] = {"expectancy_r": -0.2, "trades": 118, "entry_delay_bars": 1}
    assert lab(delayed) == "FRAGILE"
    assert lab(_res(120, 0.3, top2_share=0.7)) == "FRAGILE"         # rests on one or two trades
    assert lab(_res(120, 0.3, best_month_share=0.8)) == "FRAGILE"   # one lucky month
    assert lab(_res(120, 0.3, evaluated="validation", holdout="sealed")) == "PRELIMINARY"
    assert lab(_res(120, 0.3, holdout="reused after a design change")) == "PRELIMINARY"


def test_short_history_is_inconclusive_even_with_great_numbers() -> None:
    out = evidence_gate.label(_res(400, 0.9), {"calendar_months": 2.3, "coverage": 0.965}, GATE)
    assert out["label"] == "INCONCLUSIVE" and any("months" in x for x in out["reasons"])


# --- the whole experiment: sealed holdout, registry, waterfall, labels ------------------------------------------
@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return ex.run(m5_market(5000), LIMITS, INST, None, "synthetic", now=FAR, check_lookahead=False)


def test_holdout_stays_sealed_by_default(report: dict[str, Any]) -> None:
    for r in report["standalone"]["results"] + report["top_down"]["results"]:
        if r.get("evaluated_on"):
            assert r["evaluated_on"] == "validation"
            assert r["out_of_sample"].get("sealed") is True and r["out_of_sample"]["trades"] is None
            assert r["evidence"]["label"] != "PROVISIONAL LEADER"
    assert report["registry"]["holdout"] == "sealed"


def test_every_row_has_a_label_scenarios_and_the_registry(report: dict[str, Any]) -> None:
    rows = report["standalone"]["results"] + report["top_down"]["results"]
    for r in rows:
        assert r["evidence"]["label"] in evidence_gate.LABELS
    evaluated = [r for r in rows if r.get("scenarios")]
    assert evaluated
    for r in evaluated:
        assert {"optimistic", "central", "stressed", "before_costs"} <= set(r["scenarios"])
    # synthetic data is about three weeks long: nothing can be more than INCONCLUSIVE (or REJECTED)
    assert {r["evidence"]["label"] for r in rows} <= {"INCONCLUSIVE", "REJECTED"}
    reg = report["registry"]
    assert reg["variants_tried"] == len(rows) and reg["dataset_hash"] and reg["design_hash"] and reg["code_commit"]
    assert report["run_id"] == reg["run_id"]
    assert "variants" in report["multiple_testing"]["warning"]
    for row in report["standalone"]["ranking"]:
        assert "label" in row and "evaluated_on" in row


def test_higher_costs_never_improve_a_result(report: dict[str, Any]) -> None:
    for r in report["standalone"]["results"] + report["top_down"]["results"]:
        sc = r.get("scenarios") or {}
        c, s, o, b = (sc.get(k, {}).get("total_pnl") for k in ("central", "stressed", "optimistic", "before_costs"))
        if None in (c, s, o, b):
            continue
        assert b >= o - 1e-6 and o >= c - 1e-6 and c >= s - 1e-6, (r["strategy"], r["combination"], b, o, c, s)


def test_waterfall_accounts_for_every_candle(report: dict[str, Any]) -> None:
    falls = [w for w in report["waterfall"] if not w.get("error")]
    assert falls and {w["timeframe"] for w in falls} >= {"M5", "H1"}
    for w in falls:
        assert sum(w["categories"].values()) + w["approved"] <= w["candles"]
        if w["steps"]:
            assert w["steps"][-1]["remaining"] == w["candles"] - sum(w["categories"].values())
        assert set(w["categories"]) == set(ex.WATERFALL_ORDER)


def test_registry_hashes_and_holdout_lock(tmp_path: Path) -> None:
    df = m5_market(800)
    h1 = registry.dataset_hash(df)
    changed = df.copy()
    changed.iloc[5, changed.columns.get_loc("close")] += 0.01
    assert registry.dataset_hash(df) == h1 != registry.dataset_hash(changed)
    assert registry.holdout_status("design-a", "2026-11-20", tmp_path) == "fresh"
    assert registry.holdout_status("design-a", "2026-11-20", tmp_path) == "fresh"
    assert registry.holdout_status("design-b", "2026-11-25", tmp_path) == "reused after a design change"
    registry.record({"run_id": "x1"}, tmp_path)
    registry.record({"run_id": "x2"}, tmp_path)
    assert [r["run_id"] for r in registry.history(tmp_path)] == ["x2", "x1"]


def test_unsealed_run_records_the_lock(tmp_path: Path) -> None:
    cfg = ex.load_config()
    cfg = {**cfg, "holdout": {"sealed": False}, "waterfall": False}
    rep = ex.run(m5_market(5000), LIMITS, INST, None, "synthetic", now=FAR, cfg=cfg, check_lookahead=False,
                 folder=tmp_path)
    assert rep["registry"]["holdout"] == "fresh" and (tmp_path / "holdout_lock.json").is_file()
    r = next(x for x in rep["standalone"]["results"] if x.get("evaluated_on"))
    assert r["evaluated_on"] == "out_of_sample" and r["out_of_sample"].get("sealed") is None
    ex.save(rep, tmp_path)
    assert registry.history(tmp_path)[0]["run_id"] == rep["run_id"]


def test_raw_data_problems_are_counted() -> None:
    df = m5_market(300)
    bad = pd.concat([df, df.iloc[[10]]])                    # a duplicate
    bad.iloc[20, bad.columns.get_loc("high")] = bad.iloc[20]["low"] - 1   # high below low
    out = ex.raw_checks(bad)
    assert out["duplicate_bars"] == 1 and out["out_of_order_bars"] == 1 and out["invalid_ohlc_bars"] == 1
