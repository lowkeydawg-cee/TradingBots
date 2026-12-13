"""Combined book: momentum leader + a second rule, on the same period (Saint's idea 8). Nothing here trades.

    python scripts/portfolio_check.py --pin-cuts data/experiment/experiment_v2/<round-two report>.json
        # validation period of that report (the default); add --period holdout only with Saint's OK
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from app.backtesting import experiment, portfolio
from app.container import build
from app.domain.enums import Granularity
from app.logging_config import configure_logging
from app.settings import Settings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pin-cuts", required=True, help="report whose validation/holdout dates define the period")
    ap.add_argument("--rules", default="donchian_momentum_v1,regime_reversion_v1")
    ap.add_argument("--timeframes", default="M30,H1")
    ap.add_argument("--period", default="validation", choices=["validation", "holdout"])
    ap.add_argument("--config", default="config/experiment_v3.yaml")
    a = ap.parse_args()
    configure_logging("WARNING", False)
    c = build(Settings(), create_tables=True)
    from app.context.point_in_time import backtest_blackout
    m5, label = experiment.dataset(c, "stored")
    news = backtest_blackout(c.sessions, c.settings.news_blackouts_config)
    cfg = experiment.load_config(Path(a.config))
    periods = json.loads(Path(a.pin_cuts).read_text())["periods"]
    v, o = (pd.Timestamp(periods[k]) for k in ("validation_from", "out_of_sample_from"))
    start, end = (v, o) if a.period == "validation" else (o, None)
    now = datetime.now(UTC)
    report = {"created": now.isoformat(), "data": label, "period": a.period, "from": str(start),
              "to": str(end) if end is not None else "end of data", "books": {}}
    for tf in a.timeframes.split(","):
        g = Granularity(tf)
        books = {sid: portfolio.rule_trades(sid, m5, g, cfg, c.limits, c.instrument, news, start, end, now)
                 for sid in a.rules.split(",")}
        report["books"][tf] = portfolio.combine(books)
        print(f"\n=== {tf} ({a.period} {start:%Y-%m-%d} to {end:%Y-%m-%d}) ===" if end is not None else
              f"\n=== {tf} ({a.period} from {start:%Y-%m-%d}) ===")
        print(json.dumps(report["books"][tf], indent=1))
    out = experiment.OUT_DIR / "portfolio" / f"portfolio-{a.period}-{now:%Y%m%dT%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print("saved", out)


if __name__ == "__main__":
    main()
