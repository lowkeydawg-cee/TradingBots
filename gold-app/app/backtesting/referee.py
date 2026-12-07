"""Deterministic strategy referee.

Input: a fair-comparison report (app/backtesting/compare.py). For every strategy version it compares, on UNSEEN
data only: out-of-sample expectancy, profit factor, max drawdown, largest loss in R, max losing streak, trade count,
average trade, net result after costs (and with costs doubled), stability across months, across volatility regimes
and across walk-forward windows, and how much it leans on bad data.

It REJECTS a strategy for: negative out-of-sample expectancy, too few trades, catastrophic drawdown or loss, failure
once spread and slippage are made worse, look-ahead bias, or unstable results across periods.

It never picks a winner from training or validation numbers. If no strategy passes, the answer is "no winner".
A passing strategy is only a candidate: making it the one the app uses is always the owner's decision.
Claude may explain this report (Purpose.VERSION_COMPARISON) but the explanation is stored apart and cannot change it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from app.settings import ROOT

CONFIG = ROOT / "config" / "referee.yaml"
PASS, REJECTED, NO_WINNER = "PASS", "REJECTED", "NO WINNER"


def load_rules(path: Path = CONFIG) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text()))


def _share(groups: dict[str, Any], min_trades: int = 1) -> tuple[int, int]:
    used = [v for v in (groups or {}).values() if int(v.get("trades") or 0) >= min_trades]
    return sum(1 for v in used if (v.get("pnl") or 0) > 0), len(used)


def judge_one(s: dict[str, Any], rules: dict[str, Any]) -> dict[str, Any]:
    r, w = rules["reject_if"], rules.get("warn_if") or {}
    oos = s.get("out_of_sample") or {}
    x2 = s.get("out_of_sample_double_costs") or {}
    wf = s.get("walk_forward") or {}
    n = int(oos.get("trades") or 0)
    months_up, months = _share(oos.get("by_month") or {})
    vol_up, vols = _share({k: v for k, v in (oos.get("by_volatility") or {}).items() if k != "unknown"}, 3)
    folds = wf.get("folds") or []
    folds_up = sum(1 for f in folds if (f.get("pnl") or 0) > 0)
    folds_used = sum(1 for f in folds if f.get("trades"))
    metrics = {
        "trades": n, "expectancy_r": oos.get("expectancy_r"), "profit_factor": oos.get("profit_factor"),
        "max_drawdown_pct": oos.get("max_drawdown_pct"), "largest_loss_r": oos.get("largest_loss_r"),
        "max_losing_streak": oos.get("max_consecutive_losses"), "average_trade_usd": oos.get("expectancy_usd"),
        "net_after_costs_usd": oos.get("total_pnl"), "double_costs_expectancy_r": x2.get("expectancy_r"),
        "double_costs_net_usd": x2.get("total_pnl"),
        "profitable_months": f"{months_up}/{months}", "profitable_volatility_regimes": f"{vol_up}/{vols}",
        "profitable_walk_forward_windows": f"{folds_up}/{folds_used}", "walk_forward_expectancy_r": wf.get(
            "expectancy_r"), "data_gap_share": s.get("data_gap_share"), "lookahead_check": s.get("lookahead_check"),
    }
    reasons: list[str] = []
    e = oos.get("expectancy_r")
    if n < r["min_trades"]:
        reasons.append(f"too few trades: {n} out-of-sample (need {r['min_trades']})")
    if e is None or e <= r["min_expectancy_r"]:
        reasons.append(f"out-of-sample expectancy {e if e is not None else 'n/a'}R is not above "
                       f"{r['min_expectancy_r']}R")
    dd = oos.get("max_drawdown_pct")
    if dd is not None and dd >= r["max_drawdown_pct"]:
        reasons.append(f"catastrophic drawdown {dd:.0%} (limit {r['max_drawdown_pct']:.0%})")
    worst = oos.get("largest_loss_r")
    if worst is not None and worst < r["worst_trade_r"]:
        reasons.append(f"a single loss of {worst}R (limit {r['worst_trade_r']}R)")
    streak = oos.get("max_consecutive_losses")
    if streak is not None and streak > r["max_losing_streak"]:
        reasons.append(f"{streak} losses in a row (limit {r['max_losing_streak']})")
    e2 = x2.get("expectancy_r")
    if n and (e2 is None or e2 <= r["double_costs_min_expectancy_r"]):
        reasons.append(f"fails with doubled spread and slippage ({e2 if e2 is not None else 'n/a'}R per trade)")
    if s.get("lookahead_check") != "passed":
        reasons.append("look-ahead check failed")
    if n:
        if months < r["min_months_with_trades"] or months_up / max(months, 1) < r["min_profitable_month_share"]:
            reasons.append(f"unstable across months: {months_up} of {months} months profitable")
        if folds_used and folds_up / folds_used < r["min_profitable_fold_share"]:
            reasons.append(f"unstable across walk-forward windows: {folds_up} of {folds_used} profitable")
        if vols and vol_up < min(r["min_profitable_vol_regimes"], vols):
            reasons.append(f"unstable across volatility regimes: {vol_up} of {vols} profitable")
    warnings = []
    gs = s.get("data_gap_share")
    if gs is not None and gs > w.get("max_data_gap_share", 1.0):
        warnings.append(f"{gs:.0%} of trades came right after missing data")
    return {"id": s["id"], "version": s["version"], "verdict": REJECTED if reasons else PASS, "reasons": reasons,
            "warnings": warnings, "metrics": metrics,
            "not_used_for_the_verdict": {"training_expectancy_r": (s.get("training") or {}).get("expectancy_r"),
                                         "validation_expectancy_r": (s.get("validation") or {}).get("expectancy_r")}}


def judge(report: dict[str, Any], rules: dict[str, Any] | None = None) -> dict[str, Any]:
    rules = rules or load_rules()
    rows = [judge_one(s, rules) for s in report.get("strategies", [])]
    passed = [x for x in rows if x["verdict"] == PASS]
    best = max(passed, key=lambda x: (x["metrics"]["expectancy_r"] or 0, x["metrics"]["trades"]), default=None)
    return {
        "created": datetime.now(UTC).isoformat(), "granularity": report.get("granularity"),
        "source": report.get("source"), "periods": report.get("periods"), "rules": rules,
        "strategies": rows,
        "outcome": best["id"] if best else NO_WINNER,
        "outcome_text": (f"{best['id']} passed every rule on unseen data. It is a candidate only: switching what the "
                         "app trades is the owner's decision." if best else
                         "No strategy passed every rule on unseen data. No winner is declared."),
        "explanation": None,        # filled separately by Claude, if available; never changes the verdict
        "note": "Verdicts use out-of-sample and walk-forward results only. Past results promise nothing.",
    }


def explain(ref: dict[str, Any], client: Any) -> dict[str, Any]:
    """Asks Claude (if available) to explain the verdicts in plain English. Returns a NEW dict: the verdicts are
    copied unchanged and the explanation sits in its own field. A missing or failed explanation changes nothing."""
    import json

    from app.llm.client import Purpose

    out = {**ref, "strategies": [dict(s) for s in ref["strategies"]]}
    facts = {k: ref[k] for k in ("granularity", "periods", "outcome", "outcome_text")} | {
        "strategies": [{k: s[k] for k in ("id", "verdict", "reasons", "warnings", "metrics")}
                       for s in ref["strategies"]]}
    prompt = ("Explain this strategy referee report to the owner in under 250 words. Start by stating the outcome "
              f"exactly as given ({ref['outcome']}). Then one short paragraph per strategy on why it passed or was "
              "rejected, then what measurement would most change the picture. Do not change any verdict.\n\n"
              + json.dumps(facts, default=str))
    res = client.ask(Purpose.VERSION_COMPARISON, prompt, subject=f"referee {ref.get('granularity')}",
                     must_mention=str(ref["outcome"]))
    out["explanation"] = {"ok": res.ok, "text": res.text, "model": res.model,
                          "reason": res.reason or None, "call_id": res.call_id,
                          "note": "Written by Claude from the report above. It cannot change any verdict."}
    return out
