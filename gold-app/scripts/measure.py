"""Measurement run on real gold history: rejection attribution + strict/balanced/benchmark comparison + referee.

    python scripts/measure.py                    # H1 and D, Yahoo's long history plus the stored archive
    python scripts/measure.py --granularity H1 --source stored

Writes data/attribution/attribution-<tf>.json/.csv and data/referee/referee-<tf>.json. Prints a short summary.
Claude explains the referee report only if ANTHROPIC_API_KEY is set (and never changes it). Nothing here trades.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import pandas as pd

from app.backtesting import measurement
from app.container import build
from app.domain.enums import Granularity
from app.llm.client import build_client
from app.logging_config import configure_logging
from app.settings import Settings


def candles(c, g: Granularity, source: str) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    stored = c.candles.load(g, limit=200_000)
    if source == "stored":
        return stored
    long = c.provider.full_history(g) if hasattr(c.provider, "full_history") else c.provider.candles(g, 100_000)
    both = pd.concat([long, stored[["open", "high", "low", "close", "volume"]]]) if len(stored) else long
    return both[~both.index.duplicated(keep="last")].sort_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--granularity", action="append", choices=[g.value for g in Granularity])
    ap.add_argument("--source", default="long", choices=["long", "stored"])
    a = ap.parse_args()
    s = Settings()
    configure_logging("WARNING", False)
    c = build(s, create_tables=True)
    llm = build_client(c.sessions, s.anthropic_api_key.get_secret_value())
    for tf in a.granularity or ["H1", "D"]:
        g = Granularity(tf)
        df = candles(c, g, a.source)
        res = measurement.run(df, g, c.limits, c.instrument, c.blackout, source=a.source, llm=llm)
        print(f"\n=== {tf}: {len(df)} candles {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d} ===")
        for x in res["attribution"]["strategies"]:
            top = sorted(((k, v["count"]) for k, v in (x.get("first_reason_candidates") or {}).items()
                          if v["count"]), key=lambda kv: -kv[1])[:4]
            print(f"{x['id']:22} candidates {x.get('candidate_setups', 0):6} approved {x.get('approved', 0):4} "
                  f"trades/yr {x.get('trades_per_year')}  top first reasons {top}")
        ref = res["referee"]
        print("referee:", ref["outcome"])
        for r in ref["strategies"]:
            print(f"  {r['id']:22} {r['verdict']:8} " + "; ".join(r["reasons"][:3]))
        print(json.dumps((ref.get("explanation") or {}).get("reason")))


if __name__ == "__main__":
    main()
