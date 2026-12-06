"""Fills the database (and data/raw/synthetic_gold.csv) with MADE-UP candles so the app can be tried offline.

    python scripts/seed_demo_data.py --bars 1500 --granularity D

The candles are synthetic: anything a backtest says about them says nothing about real gold.
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from app.container import build
from app.domain.enums import Granularity
from app.logging_config import configure_logging
from app.market_data.synthetic import synthetic_candles, write_csv
from app.settings import ROOT, Settings
from app.storage.database import session_scope
from app.storage.repositories import CandleRepository


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bars", type=int, default=1500)
    ap.add_argument("--granularity", default="D", choices=[g.value for g in Granularity])
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    s = Settings()
    configure_logging(s.log_level, s.log_json)
    g = Granularity(a.granularity)
    df = synthetic_candles(a.bars, g, a.seed, end=None)
    path = ROOT / "data" / "raw" / "synthetic_gold.csv"
    write_csv(df, str(path))
    c = build(s, create_tables=True)
    with session_scope(c.sessions) as ses:
        n = CandleRepository(ses).upsert(g, df, "synthetic")
    print(f"stored {n} synthetic {g.value} candles; CSV at {path}. These are NOT real prices.")


if __name__ == "__main__":
    main()
