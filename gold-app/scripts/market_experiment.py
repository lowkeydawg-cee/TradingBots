"""Run the gold timeframe experiment, unchanged, on another market (config/markets.yaml). Research only.

    python scripts/market_experiment.py import BTCUSDT          # Binance five-minute history since markets.yaml start
    python scripts/market_experiment.py import EURUSD           # Twelve Data (needs TWELVEDATA_API_KEY; ~100 calls)
    python scripts/market_experiment.py run BTCUSDT             # same strategies, timeframes, splits and evidence gate
    python scripts/market_experiment.py run all                 # every market that has stored candles

Reports go to data/experiment/markets/<KEY>/. Nothing here trades; the app itself stays gold-only.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import _bootstrap  # noqa: F401

from app.backtesting import experiment, markets
from app.domain.enums import Granularity
from app.logging_config import configure_logging


def _import(key: str, base: str | None = None, start_at: str | None = None) -> None:
    m = markets.market(key)
    cfg = markets.load_config()
    start = datetime.fromisoformat(start_at or cfg["start"]).replace(tzinfo=UTC)
    base_g = Granularity(base) if base else markets.base_of(key)
    have = markets.load_candles(key, base_g=base_g)
    if len(have) and m["source"] == "binance":       # Binance never refuses: just continue from the last candle
        start = max(start, have.index[-1].to_pydatetime())
    end = datetime.now(UTC)
    print(f"{key}: downloading {base_g.value} candles {start:%Y-%m-%d} to {end:%Y-%m-%d} from {m['source']}")
    failed: list[str] = []
    if m["source"] == "binance":
        if base_g.value != "M5":
            raise SystemExit("Binance imports are five-minute only (they are free); remove `base` for this market")
        df = markets.fetch_binance(m["symbol"], start, end)
    elif m["source"] == "twelvedata":
        from app.settings import Settings
        key_ = Settings().twelvedata_api_key.get_secret_value()
        if not key_:
            raise SystemExit("TWELVEDATA_API_KEY is not set")
        df, failed = markets.fetch_twelvedata(m["symbol"], key_, start, end, have=have,   # fills holes only
                                              base_g=base_g)
    else:
        raise SystemExit(f"unknown source {m['source']}")
    path = markets.save_candles(key, df, base_g=base_g)
    total = markets.load_candles(key, base_g=base_g)
    if total.empty:
        print(f"{key}: nothing stored yet")
    else:
        print(f"{key}: +{len(df)} candles, {len(total)} stored ({total.index[0]} to {total.index[-1]}) in {path}")
    if failed:
        print("failed months (rerun import later to fill them):", ", ".join(failed))


def _run(key: str, skip_lookahead: bool, config: str | None = None, pin_from: str | None = None,
         base_g: Granularity | None = None) -> dict:
    from app.container import build
    from app.context.point_in_time import backtest_blackout
    from app.settings import Settings
    c = build(Settings(), create_tables=True)
    news = backtest_blackout(c.sessions, c.settings.news_blackouts_config)
    from pathlib import Path
    base = experiment.load_config(Path(config)) if config else None
    folder = experiment.OUT_DIR / "markets" / key / (Path(config).stem if config else "")
    if pin_from:      # a holdout check: exactly the cut dates this market's earlier (sealed) run left unseen
        src = experiment.OUT_DIR / "markets" / key / pin_from / "latest.json"
        if not src.is_file():
            raise SystemExit(f"{key}: no earlier report at {src}; refusing to pick new cut dates for a holdout check")
        periods = json.loads(src.read_text())["periods"]
        base = base or experiment.load_config()
        pin = {k: periods[k] for k in ("validation_from", "out_of_sample_from")}
        base["splits"] = {**base["splits"], "pinned": pin}
        print(f"{key}: cut dates pinned from {src}: {base['splits']['pinned']}")
    rep = markets.run(key, c.limits, c.instrument, news, base_cfg=base, check_lookahead=not skip_lookahead,
                      folder_out=folder, progress=lambda msg: print(f"{key} {msg}", flush=True),
                      base_override=base_g)
    path = experiment.save(rep, folder)
    dq = rep["data_quality"]
    print(f"\n##### {key}: {rep['market']['name']}, {dq.get('calendar_months')} months, coverage {dq.get('coverage')}, "
          f"costs {rep['market']['costs_round_trip_bp']} bp round trip; judged on {rep['periods']}")
    for mode in ("standalone", "top_down"):
        print(f"=== {mode} ===")
        for r in rep[mode]["ranking"]:
            print(f"{r['rank']:2} {r['strategy']:22} {r['combination']:34} trades {r['oos_trades']:4} "
                  f"exp {r['oos_expectancy_r']}R  stressed {r['stressed_expectancy_r']}R  "
                  f"PF {r['oos_profit_factor']}  {r['label']}")
    print("saved", path)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["import", "run"])
    ap.add_argument("market", help="a key from config/markets.yaml, or 'all'")
    ap.add_argument("--skip-lookahead", action="store_true")
    ap.add_argument("--config", default=None, help="another experiment design (default: config/experiment.yaml); "
                    "reports then go to data/experiment/markets/<KEY>/<file name>/")
    ap.add_argument("--pin-cuts-from", default=None, help="holdout checks: reuse the cut dates of the latest report "
                    "in data/experiment/markets/<KEY>/<this name>/ (e.g. experiment_momentum_markets)")
    ap.add_argument("--base", default=None, choices=["M5", "M30", "H1", "D"],
                    help="candle size to download/test instead of the market's own (e.g. D for the daily test)")
    ap.add_argument("--start", default=None, help="import from this date instead of markets.yaml start (YYYY-MM-DD)")
    a = ap.parse_args()
    configure_logging("WARNING", False)
    keys = list(markets.load_config()["markets"]) if a.market == "all" else [a.market]
    summary = {}
    for k in keys:
        if a.action == "import":
            _import(k, a.base, a.start)
        elif len(markets.load_candles(k, base_g=Granularity(a.base) if a.base else None)) < 200:
            print(f"{k}: no stored candles, skipped (run import first)")
        else:
            rep = _run(k, a.skip_lookahead, a.config, a.pin_cuts_from, Granularity(a.base) if a.base else None)
            summary[k] = [{"strategy": r["strategy"], "combination": r["combination"], "trades": r["oos_trades"],
                           "expectancy_r": r["oos_expectancy_r"], "label": r["label"]}
                          for mode in ("standalone", "top_down") for r in rep[mode]["ranking"]]
    if summary:
        out = experiment.OUT_DIR / "markets" / "summary.json"
        out.write_text(json.dumps(summary, indent=1))
        print("summary", out)


if __name__ == "__main__":
    main()
