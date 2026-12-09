"""Imports historical gold candles into the candle store, with a provenance manifest (data/manifests/). Market
data only: no account, no orders.

    python scripts/import_history.py --provider twelvedata            # 24 months of M5 (needs TWELVEDATA_API_KEY)
    python scripts/import_history.py --provider twelvedata --months 36
    python scripts/import_history.py --provider deriv                 # Deriv (blocked from Rwanda)

The import walks back one month at a time, so a dropped connection loses at most one month (rerun to fill it:
stored candles are replaced by identical ones, never duplicated). Afterwards:

    python scripts/timeframe_experiment.py --provider twelvedata --source stored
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
from app.market_data.quality_service import in_trading_hours
from app.settings import Settings
from app.storage.database import session_scope
from app.storage.repositories import CandleRepository

TERMS = {"deriv": "Deriv public API market data (https://api.deriv.com). For personal research; check Deriv's terms "
                  "before redistributing.",
         "twelvedata": "Twelve Data free plan (https://twelvedata.com). For personal research; the free plan does not "
                       "allow redistribution."}
CONSTRUCTION = {"deriv": "provider candles built by Deriv from its quote ticks (ticks_history, style=candles), "
                         "open-time stamped, closed candles only",
                "twelvedata": "provider candles from Twelve Data time_series (spot XAU/USD, timezone UTC), open-time "
                              "stamped, closed candles only"}


def _source(provider: str, s: Settings):  # type: ignore[no-untyped-def]
    if provider == "deriv":
        from app.market_data.deriv_adapter import LIMITATIONS, SYMBOL, DerivGold
        return DerivGold(s.deriv_app_id), SYMBOL, LIMITATIONS
    from app.market_data.twelvedata_adapter import LIMITATIONS as TD_LIMITS
    from app.market_data.twelvedata_adapter import SYMBOL as TD_SYMBOL
    from app.market_data.twelvedata_adapter import TwelveDataGold
    key = s.twelvedata_api_key.get_secret_value()
    if not key:
        raise SystemExit("TWELVEDATA_API_KEY is not set in .env")
    return TwelveDataGold(key, 0.0), TD_SYMBOL, TD_LIMITS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--months", type=int, default=24)
    ap.add_argument("--granularity", default="M5", choices=["M5", "M10", "M15", "M30", "H1", "H4", "D"])
    ap.add_argument("--provider", default="twelvedata", choices=["twelvedata", "deriv"])
    a = ap.parse_args()
    configure_logging("WARNING", False)
    s = Settings()
    c = build(s, create_tables=True)
    g = Granularity(a.granularity)
    src, symbol, limitations = _source(a.provider, s)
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
    shut = ~in_trading_hours(pd.DatetimeIndex(raw.index), g.seconds)
    outside = int(shut.sum())
    raw = raw[~shut]                      # flat weekend / daily-break prints from the feed are not market prices
    meta = manifest.build(raw, a.provider, symbol, g, bid_ask=False, construction=CONSTRUCTION[a.provider],
                          terms=TERMS[a.provider], limitations=limitations)
    meta["failed_windows"] = failed
    meta["bars_outside_trading_hours_dropped"] = outside
    clean = closed_only(raw[~raw.index.duplicated(keep="last")].sort_index(), g)
    with session_scope(c.sessions) as ss:
        stored = CandleRepository(ss).upsert(g, clean, a.provider)
    path = manifest.save(meta)
    print(f"\nstored {stored} {g.value} candles from {meta['first']} to {meta['last']}")
    print(f"coverage {meta['coverage']}, missing {meta['missing_bars']}, duplicates {meta['duplicate_bars']}, "
          f"invalid {meta['invalid_ohlc_bars']}, failed windows {len(failed)}, "
          f"outside trading hours dropped {outside}")
    print("manifest", path)


if __name__ == "__main__":
    main()
