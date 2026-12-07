"""Source agreement: GREEN, YELLOW or RED, from fresh pairwise comparisons against the execution source.

Rules (config/source_agreement.yaml):
- RED: the execution source is missing, failing or stale, or any fresh reference diverges by more than red_bp.
  New paper entries are paused and a data-quality incident is logged;
- YELLOW: no reference is configured or fresh, a reference is stale/failing, or one diverges by more than green_bp.
  Monitoring continues; new paper entries are blocked;
- GREEN: fresh execution price, every configured reference fresh and within green_bp.
Prices are never averaged: the execution price is the only one decisions and simulated fills ever use.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.context.sources import SourceSnapshot
from app.market_data.quality_service import market_open
from app.settings import ROOT

CONFIG = ROOT / "config" / "source_agreement.yaml"
GREEN, YELLOW, RED = "GREEN", "YELLOW", "RED"


@lru_cache(maxsize=2)
def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text()))


@dataclass
class Agreement:
    level: str
    execution_provider: str
    reasons: list[str] = field(default_factory=list)
    max_divergence_bp: float | None = None
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    market_open: bool = True
    checked_at: str = ""

    @property
    def entries_allowed(self) -> bool:
        return self.level == GREEN

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["entries_allowed"] = self.entries_allowed
        d["meaning"] = {GREEN: "Fresh data and the sources agree.",
                        YELLOW: "Monitoring only: new paper entries are blocked.",
                        RED: "New paper entries paused: data-quality incident."}[self.level]
        return d


def _fresh(s: SourceSnapshot, limit: float, is_open: bool) -> bool:
    if not s.ok:
        return False
    if not is_open:                     # weekend or daily break: prices stand still, age says nothing
        return True
    return s.age_seconds is not None and s.age_seconds <= limit


def classify(execution: SourceSnapshot, references: list[SourceSnapshot], expected: list[str],
             history: dict[str, list[float]] | None = None, now: datetime | None = None,
             cfg: dict[str, Any] | None = None) -> Agreement:
    cfg = cfg or load_config()
    now = now or datetime.now(UTC)
    is_open = market_open(now)
    ag = Agreement(level=GREEN, execution_provider=execution.provider, market_open=is_open,
                   checked_at=now.isoformat())
    red: list[str] = []
    yellow: list[str] = []
    ages = cfg["max_age_seconds"]
    ag.sources[execution.provider] = {"role": "execution", "status": execution.provider_status,
                                      "mid": execution.mid, "age_seconds": execution.age_seconds}
    if not execution.ok:
        red.append(f"execution source {execution.provider} unavailable ({execution.provider_status}"
                   f"{': ' + execution.error_status if execution.error_status else ''})")
    elif not _fresh(execution, ages["execution"], is_open):
        red.append(f"execution price from {execution.provider} is stale ({execution.age_seconds:g} s old)")
    seen = {r.provider for r in references}
    for name in expected:
        if name not in seen:
            yellow.append(f"reference {name} is configured but has no reading (missing key or not built)")
    if not expected:
        yellow.append("no reference source configured: the execution price cannot be verified")
    biggest: float | None = None
    fresh_refs = 0
    basis = cfg.get("basis") or {}
    for r in references:
        info: dict[str, Any] = {"role": "reference", "status": r.provider_status, "mid": r.mid,
                                "age_seconds": r.age_seconds}
        ag.sources[r.provider] = info
        if not r.ok:
            yellow.append(f"reference {r.provider} failed ({r.provider_status}"
                          f"{': ' + r.error_status if r.error_status else ''})")
            continue
        if not _fresh(r, ages["reference"], is_open):
            yellow.append(f"reference {r.provider} is stale ({r.age_seconds:g} s old)")
            continue
        fresh_refs += 1
        if not execution.ok or execution.mid is None or r.mid is None:
            continue
        raw = (execution.mid - r.mid) / r.mid * 10_000
        info["raw_bp"] = round(raw, 1)
        past = (history or {}).get(r.provider, [])[-int(basis.get("window", 50)):]
        offset = 0.0
        if basis.get("mode") == "rolling_median" and len(past) >= int(basis.get("min_points", 10)):
            offset = statistics.median(past)
            info["basis_bp"] = round(offset, 1)
        elif basis.get("mode") == "rolling_median":
            info["basis_bp"] = None
            info["note"] = f"compared raw: only {len(past)} past readings for the basis"
        adj = abs(raw - offset)
        info["divergence_bp"] = round(adj, 1)
        biggest = adj if biggest is None else max(biggest, adj)
        if adj > cfg["red_bp"]:
            red.append(f"{r.provider} differs from {execution.provider} by {adj:.0f} bp (limit {cfg['red_bp']})")
        elif adj > cfg["green_bp"]:
            yellow.append(f"{r.provider} differs from {execution.provider} by {adj:.0f} bp "
                          f"(green up to {cfg['green_bp']})")
    if expected and fresh_refs == 0 and not any("failed" in y or "stale" in y for y in yellow):
        yellow.append("no fresh reference price to compare with")
    if not is_open:
        ag.reasons.append("market closed: freshness not required, prices compared as they stand")
    ag.max_divergence_bp = round(biggest, 1) if biggest is not None else None
    ag.level = RED if red else YELLOW if yellow else GREEN
    ag.reasons = red + yellow + ag.reasons
    return ag
