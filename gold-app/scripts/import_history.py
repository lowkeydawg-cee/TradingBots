"""Imports historical gold candles from Deriv's public price service into the candle store, with a provenance
manifest (data/manifests/). Market data only: no login, no account, no orders.

    python scripts/import_history.py                       # 24 months of M5 (the experiment's base timeframe)
    python scripts/import_history.py --months 36 --granularity M5

The import walks back one month at a time, so a dropped connection loses at most one month (rerun to fill it:
stored candles are replaced by identical ones, never duplicated). Afterwards:

    python scripts/timeframe_experiment.py --provider deriv
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta

import _bootstrap  # noqa: F401
import pandas as pd

from app.container import build
from app.domain.enums import Granularity
from app.logging_config import configure_logging
from app.market_data import manifest
from app.market_data.base import closed_only
from app.market_data.deriv_adapter import LIMITATIONS, SYMBOL, DerivGold
from app.settings import Settings
from app.storage.database import session_scope
from app.storage.repositories import CandleRepository

TERMS = ("Deriv public API market data (https://api.deriv.com). For personal research; check Deriv's terms before "
         "redistributing.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--months", type=int, default=24)
    ap.add_argument("--granularity", default="M5", choices=["M5", "M10", "M15", "M30", "H1", "H4", "D"])
    a = ap.parse_args()
    configure_logging("WARNING", False)
    s = Settings()
    c = build(s, create_tables=True)
    g = Granularity(a.granularity)
    src = DerivGold(s.deriv_app_id)
    end = datetime.now(UTC)
    start = end - timedelta(days=int(a.months * 30.4375))
    parts, failed = [], []
    cur = end
    while cur > start:
        lo = max(start, cur - timedelta(days=30))
        try:
            df = src.history(g, start=lo, end=cur)
            parts.append(df)
            print(f"{lo:%Y-%m-%d} to {cur:%Y-%m-%d}: {len(df)} candles")
        except Exception as exc:  # recorded and reported; rerun the script to fill the hole
            failed.append(f"{lo:%Y-%m-%d}..{cur:%Y-%m-%d}: {type(exc).__name__}: {str(exc)[:120]}")
            print("FAILED", failed[-1])
        cur = lo
    src.close()
    if not parts:
        raise SystemExit("nothing downloaded")
    raw = pd.concat(parts)
    meta = manifest.build(raw, "deriv", SYMBOL, g, bid_ask=False,
                          construction="provider candles built by Deriv from its quote ticks (ticks_history, "
                                       "style=candles), open-time stamped, closed candles only",
                          terms=TERMS, limitations=LIMITATIONS)
    meta["failed_windows"] = failed
    clean = closed_only(raw[~raw.index.duplicated(keep="last")].sort_index(), g)
    with session_scope(c.sessions) as ss:
        stored = CandleRepository(ss).upsert(g, clean, "deriv")
    path = manifest.save(meta)
    print(f"\nstored {stored} {g.value} candles from {meta['first']} to {meta['last']}")
    print(f"coverage {meta['coverage']}, missing {meta['missing_bars']}, duplicates {meta['duplicate_bars']}, "
          f"invalid {meta['invalid_ohlc_bars']}, failed windows {len(failed)}")
    print("manifest", path)


if __name__ == "__main__":
    main()
