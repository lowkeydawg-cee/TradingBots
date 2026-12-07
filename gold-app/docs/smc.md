# Smart Money Concepts (SMC) strategy: definitions, data and validation

Strategy id `smc_strict_v1`, version 1.0.0 (renamed from `smc_liquidity` 1.0.0 on 2026-12-07 with identical rules;
code: `app/strategy/smc/`, registry: `config/strategies.yaml`). A separately versioned `smc_balanced_v1` is described
at the end.
Demo and research only. It is **not** the live strategy. It never places an order: it produces a proposal,
and only the deterministic risk engine can approve a trade.

SMC ideas are treated as **hypotheses**. A chart pattern looking convincing is not evidence. The fair
comparison (`app/backtesting/compare.py`) decides whether anything here earns a place, after costs, on
prices it has never seen.

## Causality (no look-ahead)

A value for bar `t` uses only bars `0..t`. A swing pivot at bar `j` with `R` confirmation bars is **known
only from bar `j+R`**. Every detector works with that known time. Higher-timeframe values reach a lower-
timeframe bar only after the higher-timeframe candle has **closed** (close time = open time + duration).
The test `assert_no_lookahead` re-runs the strategy on shortened data and requires identical decisions.
Trades fill at the next candle's open.

## The 14 building blocks

Notation: `O,H,L,C` = open, high, low, close. `ATR` = 14-bar average true range. All tolerances are in ATR,
so the rules scale with gold's volatility.

1. **Swings.** Swing high at `j`: `H[j] > max(H[j-l..j-1])` and `H[j] >= max(H[j+1..j+r])`. Swing low
   mirrored. Known at `j+r`. Internal structure uses `l=r=2`, external uses `l=r=5`, and the higher
   timeframe uses `l=r=3`.
2. **Internal / external structure.** The same rules as above run with short pivots (internal: the setup's
   own leg) and with long pivots (external: the dealing range).
3. **BOS (break of structure).** Up-break at `t`: `C[t] > last unbroken swing high + 0.05·ATR[t-1]`. It is
   decided by the close, so a wick alone does not count. A break in the trend's direction is a BOS. The very
   first break only establishes the trend.
4. **CHoCH (change of character).** A break against the current trend. Its **protected swing** is the
   opposite swing at the moment of the break. The CHoCH is **invalidated** if a candle closes beyond that
   protected swing before a BOS confirms the new direction. The trend then returns to the previous
   direction.
5. **Equal highs / lows.** Two swings of the same kind within 50 bars whose prices differ by at most
   `0.1·ATR`. The pool sits at the more extreme of the two, known when the second swing is confirmed.
6. **Liquidity pools.** Every confirmed swing high is buy-side liquidity, every swing low is sell-side
   liquidity, and equal levels are stronger pools.
7. **Sweep.** A sell-side sweep at `t` needs four things:
   - `L[t] < level`;
   - `level − L[t] ≤ 1.0·ATR[t-1]`;
   - `C[t] > level`;
   - the pool was known before `t`.

   A close through the level without coming back is a break, not a sweep, and removes the pool. Each pool
   can be swept once. Buy-side sweeps are mirrored.
8. **Order block.** Bullish: the last bearish candle before a bullish displacement candle, where that leg
   produces an up-break of internal structure within 10 bars. The zone is that candle's `[L, H]`. It is known
   at the break bar, never earlier.
9. **Fair value gap.** Bullish FVG at `t`: `L[t] − H[t-2] ≥ 0.2·ATR[t-1]`, zone `[H[t-2], L[t]]`. Bearish
   mirrored. Zone states:
   - *fresh*: untouched;
   - *partial*: price has entered it;
   - *filled*: price reached the far edge;
   - *invalidated*: a candle closed beyond the far edge.

   States change only on bars after creation.
10. **Premium / discount.** The dealing range runs from the newest external swing low's pivot bar to now
    (lowest low), and from the newest external swing high's pivot bar to now (highest high). Below 50% is
    discount and above 50% is premium. Within ±5% of the middle is equilibrium. Outside the range is
    "outside".
11. **Higher-timeframe bias.** The value is one of:
    - *uncertain*: fewer than 60 HTF candles, no structure yet, or no HTF data;
    - *ranging*: the last two HTF structure events point opposite ways within 12 candles;
    - *bullish* or *bearish*: otherwise, the HTF structure trend.

    **Uncertain or ranging means NO TRADE.**
12. **Sessions** (UTC hours, fixed, no daylight-saving shift):
    - Asia: 0–7
    - London: 7–16
    - New York: 12–21

    Trades are allowed only in London or New York.
13. **Displacement.** `|C−O| ≥ 1.0·ATR[t-1]` and the body is at least 60% of the candle's range.
14. **Retest.** The first bar where price trades back into an order block or FVG that was created after
    the sweep.

## Timeframes

| Role | Brief | Used now | Why |
|---|---|---|---|
| Context (bias) | H4 | H4 built from the H1 candles | Same cut-off moment for both timeframes |
| Structure + setup | H1 | H1 | Yahoo has about 2 years of H1 |
| Confirmation | M15 | the H1 candle that retests the zone | Yahoo keeps only 60 days of M15 |
| Optional | M5 | not used | 60 days only |

The worker now saves M5, M15, H1 and H4 every 6 hours (`market_worker.archive`). The intraday history
therefore grows beyond Yahoo's limits, and an M15-confirmation version (a **new version number**) can be
tested once enough history exists.

## Gold filters (each gives NO TRADE with a reason code)

| Filter | Rule |
|---|---|
| Missing or stale data | A missing candle within the last 48 bars → `DATA_GAP` (the weekend close and the daily one-hour break are allowed). The risk engine separately refuses stale quotes. |
| Abnormal volatility | ATR/price above its 95th percentile of the last 500 bars → `ABNORMAL_VOLATILITY` |
| Session | Outside London / New York → `OUTSIDE_SESSION` |
| News | Inside a news blackout window → `NEWS_BLACKOUT` |
| Spread / slippage | Assumed $0.35 spread and $0.10 slippage per ounce in every test. The risk engine refuses wide live spreads. |
| No volume | Yahoo's gold futures volume is not used, so no rule depends on volume |

## The 12 setup conditions (long; short mirrored)

1. The HTF bias is bullish.
2. Data quality, volatility, session and news filters pass.
3. Sell-side liquidity was swept within the last 24 bars.
4. After the sweep, internal structure broke up (BOS or CHoCH).
5. That CHoCH was not invalidated.
6. A bullish OB or FVG formed after the sweep.
7. Price retests the zone on this bar (first touch).
8. This candle confirms: bullish and closing above the zone's bottom.
9. The entry (this close) is within `0.5·ATR` of the zone.
10. The entry is in the discount half of the dealing range.
11. The stop goes below the sweep's wick by `0.2·ATR`.
12. The target is the nearest untouched buy-side pool giving reward/risk ≥ 2. If no such pool exists, it is
    a fixed 2R target (reported as `reward_target`).

Every bar gets reason codes for the first condition that failed.

## Output

The `SMCProposal` contains:
- decision, direction, timeframe and HTF timeframe;
- setup type and structure state (bias, trends, dealing range, price zone);
- liquidity event, order block and fair value gap;
- entry zone, entry, stop, target and planned R;
- invalidation conditions, reason codes, data timestamp, strategy id and version;
- **descriptive** confidence: low, medium or high, from five optional confluences. These are equal levels,
  a second zone, a CHoCH, a liquidity target and displacement. It is **not** a probability.

It is always `advice_only`.

## Validation

1. The candles are split by time:
   - training: first 50%, default settings only;
   - validation: next 25%, choosing among **3–4 preset candidates** only;
   - out-of-sample: last 25%, run once.
2. Walk-forward: choose on one window and judge on the next, over the whole history.
3. Identical assumptions for every strategy: candles, costs, starting balance, risk limits (including the
   4-loss pause) and news rule. The strategies are SMC, EMA trend, the live volatility breakout, mean
   reversion and buy-and-hold.
4. Acceptance is decided on out-of-sample results only (`config/acceptance.yaml`). Every rule must pass:
   - at least 30 trades;
   - expectancy above 0R;
   - profit factor above 1.2;
   - maximum drawdown below 15%;
   - worst trade no worse than −1.5R;
   - the top 5 trades no more than 60% of the profit;
   - profitable in both trending and non-trending regimes;
   - the look-ahead test passes.
5. Every run is appended to `data/strategy_versions/<id>-<version>.json` with its settings, its
   train/validation/OOS/walk-forward results and its paper results.

**Versioning rule.** Rules and settings change only as a new version, written down in
`config/strategies.yaml`, and judged on fresh data. Nothing is tuned after a single loss.

## Known limitations

- Yahoo `GC=F` is futures, not spot XAU/USD. There is no real bid/ask, so the spread is assumed.
- M15 confirmation is replaced by H1 until enough M15 history has been saved.
- News windows are recurring times plus a free calendar feed, so unscheduled shocks are missed.
- The rules are strict, so trades are few. Few trades means wide uncertainty: "not enough trades" is a
  real answer.

## Balanced version (`smc_balanced_v1` 1.0.0, 2026-12-07)

Written after the strict version produced 0 trades on real data, so it may only be judged on periods it was not
designed on (the referee uses out-of-sample and walk-forward results only). Exactly four objective relaxations;
everything else (sessions, HTF bias rule, news rule, volatility and data-gap filters, stop rule, costs, risk) is the
same as strict:

| Rule | Strict | Balanced |
|---|---|---|
| Setup window (sweep to entry) | 24 bars | 48 bars |
| Minimum reward/risk, and the fixed fallback target | 2.0 | 1.5 |
| Where a long may enter in the dealing range | discount only | discount or equilibrium (not premium); shorts mirrored |
| Retest | first touch of the zone | any touch of a zone that is still valid (not invalidated) |

The defaults of `SMCParams` reproduce strict exactly; a test pins the strict decisions to hashes recorded before
these options existed.

## Rejection attribution

`app/backtesting/attribution.py` records, for every candle, the first failed rule and every failed rule in one shared
vocabulary (`insufficient_history`, `htf_bias_missing`, ... `unknown_error`). SMC codes map one to one (see
`ATTRIBUTION` in `strategy.py`). A candidate setup for SMC is a candle with a liquidity sweep inside the setup window.
Missing data (`missing_data`) and short history (`insufficient_history`) are counted apart from "no setup".
