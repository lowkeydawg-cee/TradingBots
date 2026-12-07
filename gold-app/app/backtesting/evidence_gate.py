"""One deterministic evidence gate for the experiment (config/experiment.yaml `evidence_gate`).

Labels, checked in this order (the first that applies wins):
- REJECTED      look-ahead found, or (with at least `min_trades` evaluated trades) the result fails after central costs,
                is profitable only before costs, has a catastrophic loss or a drawdown above the ceiling;
- INCONCLUSIVE  the data is too short or too patchy, or a required check did not run;
- EXPLORATORY   fewer than `min_trades` evaluated trades: too few to accept or reject anything;
- FRAGILE       collapses under stressed costs / entry delay, or depends on one or two trades or one month;
- PRELIMINARY   survives every check so far, but was judged on the validation period (holdout sealed) or the
                holdout was reused after a design change;
- PROVISIONAL LEADER  every check passed on the locked holdout after it was unsealed once for a frozen design.

The labels describe evidence in PAST data. None of them means validated or production-ready, and no label can turn
paper orders on. An LLM may explain a label; it can never change it.
"""

from __future__ import annotations

from typing import Any

REJECTED, INCONCLUSIVE, EXPLORATORY = "REJECTED", "INCONCLUSIVE", "EXPLORATORY"
FRAGILE, PRELIMINARY, LEADER = "FRAGILE", "PRELIMINARY", "PROVISIONAL LEADER"
LABELS = (LEADER, PRELIMINARY, FRAGILE, EXPLORATORY, INCONCLUSIVE, REJECTED)


def data_sufficient(dq: dict[str, Any], gate: dict[str, Any]) -> list[str]:
    out = []
    months = dq.get("calendar_months")
    if months is None or months < gate["min_calendar_months"]:
        out.append(f"only {months if months is not None else '?'} months of five-minute data (need "
                   f"{gate['min_calendar_months']}): too short to cover different market regimes")
    cov = dq.get("coverage")
    if cov is None or cov < gate["min_coverage"]:
        out.append(f"coverage {cov if cov is not None else '?'} of expected open-market candles (need "
                   f"{gate['min_coverage']})")
    return out


def label(res: dict[str, Any], dq: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    ev = res.get(res.get("evaluated_on") or "validation") or {}
    sc = res.get("scenarios") or {}
    central, stressed, before = (sc.get(k) or {} for k in ("central", "stressed", "before_costs"))
    n = int(ev.get("trades") or 0)
    e = ev.get("expectancy_r")
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool | None, detail: str) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    look = str(res.get("lookahead_check") or "not run")
    check("no look-ahead", look == "passed" if look in ("passed",) or look.startswith("FAILED") else None, look)
    data_problems = data_sufficient(dq, gate)
    check("enough clean data", not data_problems, "; ".join(data_problems) or "ok")
    check("enough trades", n >= gate["min_trades"], f"{n} evaluated trades (need {gate['min_trades']})")
    check("positive after central costs", e is not None and e > 0, f"{e}R per trade")
    be = before.get("expectancy_r")
    check("not profitable only before costs", not (be is not None and be > 0 and not (e is not None and e > 0)),
          f"before costs {be}R, after central costs {e}R")
    worst = ev.get("largest_loss_r")
    check("no catastrophic loss", worst is None or worst >= gate["worst_trade_r"],
          f"largest loss {worst}R (limit {gate['worst_trade_r']}R)")
    dd = ev.get("max_drawdown_pct")
    check("drawdown below ceiling", dd is None or dd < gate["max_drawdown_pct"],
          f"{dd} (ceiling {gate['max_drawdown_pct']})")
    se = stressed.get("expectancy_r")
    check("survives stressed costs", se is not None and se > 0, f"stressed {se}R per trade "
          f"({stressed.get('trades')} trades)")
    if sc.get("entry_delay") is not None and (sc["entry_delay"].get("entry_delay_bars") or 0) > 0:
        de = sc["entry_delay"].get("expectancy_r")
        check("survives a one-candle entry delay", de is not None and de > 0,
              f"delayed entry {de}R per trade ({sc['entry_delay'].get('trades')} trades)")
    top2 = ev.get("top2_share")
    check("not dependent on one or two trades", top2 is None or top2 <= gate["max_top2_share"],
          f"best two trades = {top2} of all winning R (limit {gate['max_top2_share']})")
    bm = ev.get("best_month_share")
    check("not concentrated in one month", bm is None or bm <= gate["max_best_month_share"],
          f"best month = {bm} of all winning months' profit (limit {gate['max_best_month_share']})")
    holdout = res.get("holdout_status") or "sealed"
    check("judged on the locked holdout", res.get("evaluated_on") == "out_of_sample" and holdout == "fresh",
          f"evaluated on {res.get('evaluated_on')}; holdout {holdout}")
    _ = central

    ok = {c["check"]: c["ok"] for c in checks}
    reasons = [c["detail"] for c in checks if c["ok"] is False]
    hard = ("positive after central costs", "not profitable only before costs", "no catastrophic loss",
            "drawdown below ceiling")
    if ok["no look-ahead"] is False or (n >= gate["min_trades"] and not all(ok[k] for k in hard)):
        word = REJECTED
    elif data_problems or ok["no look-ahead"] is None:
        word = INCONCLUSIVE
        if ok["no look-ahead"] is None:
            reasons.append(f"look-ahead check did not run ({look})")
    elif n < gate["min_trades"]:
        word = EXPLORATORY
    elif not all(ok.get(k, True) for k in ("survives stressed costs", "survives a one-candle entry delay",
                                           "not dependent on one or two trades", "not concentrated in one month")):
        word = FRAGILE
    elif not ok["judged on the locked holdout"]:
        word = PRELIMINARY
    else:
        word = LEADER
    return {"label": word, "reasons": reasons, "checks": checks,
            "note": "Evidence in past data only. No label means validated or production-ready."}
