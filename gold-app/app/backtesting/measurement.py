"""One measurement run: rejection attribution for every strategy version, then the three measured versions
(smc_strict_v1, smc_balanced_v1, ema_atr_benchmark_v1) in the fair comparison on the same candles, costs, risk,
sessions, news rules and train/validation/test dates, judged by the deterministic referee.

Results go to data/attribution/ and data/referee/. Nothing here trades.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from app.backtesting import attribution, referee
from app.backtesting import compare as comparison
from app.backtesting.engine import Costs
from app.backtesting.metrics import as_jsonable
from app.domain.enums import Granularity
from app.risk.limits import Instrument, RiskLimits
from app.risk.news_blackout import NewsBlackout
from app.settings import ROOT
from app.strategy import catalog

REFEREE_DIR = ROOT / "data" / "referee"


def three_way(df: pd.DataFrame, g: Granularity, limits: RiskLimits, instrument: Instrument,
              blackout: NewsBlackout | None, source: str = "", ids: tuple[str, ...] = catalog.MEASURED
              ) -> dict[str, Any]:
    specs = [s for s in catalog.all_strategies() if s.id in ids]
    if g is Granularity.D:
        specs = [s for s in specs if not s.id.startswith("smc_")]
    rep = comparison.compare(df, g, limits, instrument, Costs(), blackout=blackout, specs=specs, source=source)
    return dict(as_jsonable(rep))


def run(df: pd.DataFrame, g: Granularity, limits: RiskLimits, instrument: Instrument,
        blackout: NewsBlackout | None, source: str = "", llm: Any = None,
        folder_attr: Path | None = None, folder_ref: Path | None = None) -> dict[str, Any]:
    attr = attribution.run(df, g, limits, instrument, Costs(), blackout, source=source)
    attribution.save(attr, folder_attr or attribution.OUT_DIR)
    rep = three_way(df, g, limits, instrument, blackout, source)
    ref = referee.judge(rep)
    if llm is not None:
        ref = referee.explain(ref, llm)
    folder = folder_ref or REFEREE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"compare-{g.value}.json").write_text(json.dumps(rep, default=str))
    (folder / f"referee-{g.value}.json").write_text(json.dumps(ref, indent=1, default=str))
    return {"attribution": attr, "comparison": rep, "referee": ref}


def latest_referee(folder: Path = REFEREE_DIR) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in sorted(folder.glob("referee-*.json")):
        try:
            out[p.stem.split("-", 1)[1]] = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
    return out
