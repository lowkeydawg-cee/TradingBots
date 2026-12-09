# Backtesting

```bash
python scripts/run_backtest.py --granularity D            # strategy only, fast
python scripts/run_backtest.py --granularity D --pipeline # every agent, slower
```

How it avoids flattering results:

- Decisions use closed candles only; entry is at the **next candle's open**.
- If a candle touches both the stop and the target, the **stop** is assumed first.
- Gaps through a stop fill at the gap price, not the stop.
- Costs: spread $0.35 and slippage $0.10 per ounce by default; the report repeats the test at **double costs**.
- Position size comes from the same fixed-dollar risk as live trading.
- `anti_leakage.assert_no_lookahead` re-runs the decisions on shorter histories and fails if any past decision changes.
- Walk-forward: parameters are chosen on one window and scored only on the next, unseen window.

The verdict rule is fixed in advance: at least 30 trades, profit after costs, and profit in both halves of the period
(`PASSES`); otherwise `MIXED`, `LOSES` or `NOT ENOUGH TRADES`. It describes the past only.


## Evidence gate, cost scenarios and the run registry (stage 1 of the scientific-testing plan)

- **Cost scenarios** (`config/experiment.yaml` `cost_scenarios`): optimistic, central and stressed, plus a
  before-costs run. M5, M10 and five-minute entries get stricter stress (3x spread and slippage, one-candle entry
  delay). Spread widening (rollover 21-22 UTC x2.5, Asia x1.5, news windows x3) applies to central and stressed. Prices
  are mid candles, so every executable price is an assumption, and reports say so.
- **Ambiguous bars**: a trade whose stop and target were both inside one candle counts as a stop, and is flagged.
  Each row reports the share of such trades.
- **Uncertainty** (`uncertainty.py`): bootstrap 90% range of R per trade, trade-order Monte Carlo drawdown, and a
  multiple-testing warning with a "family luck" estimate. These describe the past sample only.
- **Evidence gate** (`evidence_gate.py`, `evidence_gate:` in the config) gives one label per row:
  - REJECTED, INCONCLUSIVE, EXPLORATORY, FRAGILE, PRELIMINARY or PROVISIONAL LEADER.
  - Less than 12 months of five-minute data, or under 95% coverage, is INCONCLUSIVE.
  - No label means validated or production-ready.
- **Holdout lock** (`registry.py`):
  - The newest 25% of the data stays SEALED until `holdout: {sealed: false}`. The first unsealed run locks it to the
    design hash.
  - A later run with a different design is marked "reused after a design change" and cannot reach PROVISIONAL
    LEADER.
- **Registry**: `data/experiment/registry.jsonl`, append-only. It records the run id, code commit, dataset hash,
  design hash, periods, cost scenarios, seeds, variants tried and labels. It is shown at `GET /api/experiment/registry`.
- **Rejection waterfall**: for every standalone strategy/timeframe pair, every candle is counted by the first rule that
  stopped it. Counts are grouped into DATA_UNAVAILABLE, DATA_STALE, DATA_DISAGREEMENT and NO_TRADE_NEWS / SESSION /
  SETUP / RISK.

## Long history from Deriv (stage 2) and Deriv as the primary price source (stage 3)

- `python scripts/import_history.py --months 24` imports M5 gold candles from Deriv's public price service. It uses
  market data only: no login, no account and no orders. Candles are stored under provider `deriv`, and a provenance
  manifest is written to `data/manifests/`. The manifest records timezone, timestamp convention, bid/ask availability
  (none for history), missing intervals, duplicates, invalid bars, coverage, content hash, terms and limitations.
- `python scripts/timeframe_experiment.py --provider deriv` runs the experiment on that archive only. Providers are
  never mixed. The registry records the manifest hash.
- `MARKET_DATA_SOURCE=deriv` makes Deriv the app's own price source: a live two-sided quote (bid and ask) with the
  source timestamp. Deriv's tick stream is a sampled feed, not every market trade, and its candles are built from one
  quote price per tick. Both limitations are written into every manifest.

## Point-in-time news (stage 4)

Back-tests use only news the app knew at each decision time (`app/context/point_in_time.py`).

- Recurring rules in `config/news_blackouts.yaml` (first-Friday jobs report, daily rollover, weekly reopen) apply to
  the whole history, because they are known in advance.
- Stored calendar events (from the Context tab) block trading at their scheduled time, but only from the moment the
  app first received each event (`received_at`). An event learned after it happened never blocks a past trade.
- `data/raw/calendar.csv` is left out of back-tests: it is overwritten weekly and records no first-known time. The
  live desk still uses it.
- Released and revised values are rebuilt as they stood at any moment (`value_at`); the Context API shows each
  event's `first_known` values. Back-tests never read actual, forecast or previous values.
- No past calendar is stored and none is guessed (an LLM never fills in historical news). Before the first stored
  event, history has recurring rules only; the run registry's `news_data` says so and carries a hash of the exact
  news rules used.
- Each result reports `news_blocked_signals`: buy or sell signals the news rule removed, counted separately and never
  traded.

## Twelve Data as the main price and history source (replaces Deriv, blocked from Rwanda)

- `MARKET_DATA_SOURCE=twelvedata` makes Twelve Data's spot XAU/USD the execution price: a one-minute quote with its
  source time (fresh enough for the 180-second freshness rule) and candles M5 to D. One price per bar, so the spread
  stays an assumed, labelled model.
- The free plan allows 8 requests a minute and 800 a day. The adapter counts both and refuses a request that would
  break either (a data-quality error, never a silent wait); short caches stop repeated reads spending twice.
- History: `python scripts/import_history.py --provider twelvedata --months 24` pages back month by month (about two
  requests per month of M5), paced for the free plan, and writes a provenance manifest. Then
  `python scripts/timeframe_experiment.py --provider twelvedata --source stored`.
- Reference for the GREEN / YELLOW / RED check: `REFERENCE_SOURCES=binance_paxg` (PAX Gold bid/ask from Binance's
  public data, no key). PAXG is a gold token, not spot, so its steady gap is removed by the rolling-median basis
  before comparing; only a sudden divergence shows. A source is never checked against itself.

## Forward record: the daily "yesterday" check

`app/backtesting/forward.py` (config `config/forward.yaml`, API `GET /api/forward`) logs, for every finished day
since `start`, the trades each strategy version would have opened that day on M5, M10, M15, M30 and H1, using the
app's own stored five-minute candles, the point-in-time news rule, central costs and next-candle fills. The paper
worker runs it each pass (loading the archive at most hourly). Each day is written once to `data/forward/log.jsonl`
and never re-scored, so a strategy cannot be tuned against days already seen. `summary()` totals the record per
strategy and timeframe and marks DRIFT when, after `drift.min_trades`, the forward average is more than
`drift.expectancy_gap_r` below the experiment's evaluated-period average. It never places or approves an order.
