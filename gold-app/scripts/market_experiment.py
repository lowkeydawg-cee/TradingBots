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
from app.logging_config import configure_logging


def _import(key: str) -> None:
    m = markets.market(key)
    cfg = markets.load_config()
    start = datetime.fromisoformat(cfg["start"]).replace(tzinfo=UTC)
    have = markets.load_candles(key)
    if len(have):
        start = max(start, have.index[-1].to_pydatetime())
    end = datetime.now(UTC)
    print(f"{key}: downloading five-minute candles {start:%Y-%m-%d} to {end:%Y-%m-%d} from {m['source']}")
    failed: list[str] = []
    if m["source"] == "binance":
        df = markets.fetch_binance(m["symbol"], start, end)
    elif m["source"] == "twelvedata":
        from app.settings import Settings
        key_ = Settings().twelvedata_api_key.get_secret_value()
        if not key_:
            raise SystemExit("TWELVEDATA_API_KEY is not set")
        df, failed = markets.fetch_twelvedata(m["symbol"], key_, start, end)
    else:
        raise SystemExit(f"unknown source {m['source']}")
    path = markets.save_candles(key, df)
    total = markets.load_candles(key)
    print(f"{key}: +{len(df)} candles, {len(total)} stored ({total.index[0]} to {total.index[-1]}) in {path}")
    if failed:
        print("failed months (rerun import later to fill them):", ", ".join(failed))


def _run(key: str, skip_lookahead: bool) -> dict:
    from app.container import build
    from app.context.point_in_time import backtest_blackout
    from app.settings import Settings
    c = build(Settings(), create_tables=True)
    news = backtest_blackout(c.sessions, c.settings.news_blackouts_config)
    rep = markets.run(key, c.limits, c.instrument, news, check_lookahead=not skip_lookahead,
                      progress=lambda msg: print(f"{key} {msg}", flush=True))
    folder = experiment.OUT_DIR / "markets" / key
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
    a = ap.parse_args()
    configure_logging("WARNING", False)
    keys = list(markets.load_config()["markets"]) if a.market == "all" else [a.market]
    summary = {}
    for k in keys:
        if a.action == "import":
            _import(k)
        elif len(markets.load_candles(k)) < 200:
            print(f"{k}: no stored candles, skipped (run import first)")
        else:
            rep = _run(k, a.skip_lookahead)
            summary[k] = [{"strategy": r["strategy"], "combination": r["combination"], "trades": r["oos_trades"],
                           "expectancy_r": r["oos_expectancy_r"], "label": r["label"]}
                          for mode in ("standalone", "top_down") for r in rep[mode]["ranking"]]
    if summary:
        out = experiment.OUT_DIR / "markets" / "summary.json"
        out.write_text(json.dumps(summary, indent=1))
        print("summary", out)


if __name__ == "__main__":
    main()
