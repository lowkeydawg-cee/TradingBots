"""Controlled multi-timeframe experiment (config/experiment.yaml) on five-minute gold candles from ONE provider.

    python scripts/timeframe_experiment.py                 # Yahoo's last ~60 days plus the stored M5 archive
    python scripts/timeframe_experiment.py --source stored # the stored archive only

Writes data/experiment/experiment-<time>.json and latest.json, prints both rankings. Nothing here trades.
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from app.backtesting import experiment
from app.container import build
from app.logging_config import configure_logging
from app.settings import Settings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="both", choices=["both", "stored"])
    ap.add_argument("--provider", default=None, help="use the stored archive of this provider (e.g. deriv after "
                    "scripts/import_history.py); default: the app's own market data source")
    ap.add_argument("--skip-lookahead", action="store_true", help="faster; the saved report then says 'not run'")
    ap.add_argument("--config", default=None, help="another experiment design file (e.g. config/experiment_v2.yaml); "
                    "its reports go to data/experiment/<file name>/")
    ap.add_argument("--pin-cuts", default=None, help="use the validation/holdout cut dates of this earlier report "
                    "(a data/experiment/... json), so a holdout check uses exactly the period that run left unseen")
    ap.add_argument("--skip-waterfall", action="store_true", help="skip the rejection waterfall (diagnostics only; "
                    "rankings and evidence labels do not depend on it). It is slow on multi-year data")
    ap.add_argument("--financing-bp", type=float, default=None,
                    help="DIAGNOSTIC: charge an overnight swap of this many basis points of the typical price per "
                    "day held, on every position; the report goes to "
                    "data/experiment/diagnostics/<config>-swap<bp>/ and never replaces a real result")
    a = ap.parse_args()
    configure_logging("WARNING", False)
    c = build(Settings(), create_tables=True)
    from app.context.point_in_time import backtest_blackout
    from app.market_data import manifest
    m5, label = experiment.dataset(c, a.source, a.provider)
    print(f"{len(m5)} five-minute candles from {label}: {m5.index[0]} to {m5.index[-1]}")
    news = backtest_blackout(c.sessions, c.settings.news_blackouts_config)   # point-in-time news rule
    from pathlib import Path
    cfg = experiment.load_config(Path(a.config)) if a.config else experiment.load_config()
    folder = experiment.OUT_DIR / Path(a.config).stem if a.config else None
    if a.pin_cuts:
        import json
        periods = json.loads(Path(a.pin_cuts).read_text())["periods"]
        cfg["splits"] = {**cfg["splits"], "pinned": {k: periods[k] for k in ("validation_from", "out_of_sample_from")}}
        print("cut dates pinned from", a.pin_cuts, cfg["splits"]["pinned"])
    if a.skip_waterfall:
        cfg["waterfall"] = False
    if a.financing_bp is not None:
        per_day = float(m5["close"].median()) * a.financing_bp / 1e4
        cfg["costs"] = {**cfg["costs"], "financing_usd_per_day": per_day}
        stem = Path(a.config).stem if a.config else "experiment"
        folder = experiment.OUT_DIR / "diagnostics" / f"{stem}-swap{a.financing_bp:g}"
        print(f"DIAGNOSTIC: swap {a.financing_bp:g} bp/day = ${per_day:.2f} per ounce per day; report in {folder}")
    rep = experiment.run(m5, c.limits, c.instrument, news, label, cfg=cfg, check_lookahead=not a.skip_lookahead,
                         manifest=manifest.latest(a.provider or c.provider.name),
                         folder=folder, progress=lambda m: print(m, flush=True))
    path = experiment.save(rep, folder)
    dq = rep["data_quality"]
    print(f"data: {dq['missing_m5_candles']} missing M5 candles ({dq['missing_share']}), {dq['stale_events']} "
          f"stale events, incomplete buckets dropped {dq['incomplete_buckets_dropped']}")
    print("periods:", rep["periods"])
    for mode in ("standalone", "top_down"):
        print(f"\n=== {mode} (ranked on the evaluated period, never training) ===")
        for r in rep[mode]["ranking"]:
            print(f"{r['rank']:2} {r['strategy']:22} {r['combination']:34} trades {r['oos_trades']:4} "
                  f"exp {r['oos_expectancy_r']}R  stressed {r['stressed_expectancy_r']}R  PF {r['oos_profit_factor']}"
                  f"  DD {r['oos_max_drawdown_pct']}  {r['label']}  look-ahead {r['lookahead']}")
    print("\nrun", rep["run_id"], rep["registry"]["code_commit"], "holdout", rep["registry"]["holdout"])
    print("\n" + "\n".join(rep["warnings"]))
    print("saved", path)


if __name__ == "__main__":
    main()
