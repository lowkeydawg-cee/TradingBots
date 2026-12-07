---
name: gold-strategy-research
description: Use when building, changing, testing or explaining any gold (XAU/USD) trading strategy in this repo, especially Smart Money Concepts, or when asked whether a strategy "works".
---

# Gold strategy research rules (TradingBots / gold-app)

Demo and paper money only. These rules hold for every strategy: SMC, EMA trend, breakout, mean
reversion, and anything new.

## Never
- Never place, or enable, a live-money order. Never touch withdrawals, transfers, funding or API keys.
  Fail closed unless the environment is explicitly in demo mode.
- Never let a strategy, an agent or natural-language output place an order. Strategies return a
  proposal. The deterministic risk engine (`app/risk/`) makes the final approval.
- Never call a trade or a result "guaranteed". Past results describe the past only.
- Never tune rules or settings after a loss, or after looking at out-of-sample results.
- Never log secrets, tokens or authorization headers.

## Every strategy
1. **Objective rules.** Every concept has a written mathematical definition (see `gold-app/docs/smc.md`)
   and a unit test. "Looks like an order block" is not a rule.
2. **No look-ahead.** A value at bar t uses bars 0..t only. Swing pivots count from pivot + right bars.
   Higher-timeframe data is used only after that candle has closed. Fills happen at the next open. Each
   strategy must pass `assert_no_lookahead`.
3. **Fail closed.** Missing or stale data, uncertain or ranging higher-timeframe bias, abnormal volatility,
   outside London/NY, a news blackout, or ambiguous or conflicting rules all mean **NO TRADE**, with a
   reason code.
4. **Fair comparison.** Use `app/backtesting/compare.py`. Every strategy gets the same candles, costs,
   balance, risk limits (including the 4-loss pause) and news rules, and buy-and-hold is the benchmark.
   Use the train → validation → out-of-sample split plus walk-forward. Validation chooses only among a few
   preset candidates (`StrategySpec.candidates`).
5. **Acceptance** is judged on out-of-sample results only (`config/acceptance.yaml`): enough trades,
   expectancy > 0R, PF > 1.2, drawdown limit, no catastrophic loss, not carried by 5 trades, works trending
   and non-trending, no look-ahead. "Not enough trades" is an honest answer. Report it as such.
6. **Versioning.** Any rule or setting change gets a new version in code and in `config/strategies.yaml`
   (id, version, description, created, known weaknesses), and is judged on fresh data. Results are appended
   to `data/strategy_versions/`.
7. **Report in R and in dollars**, by session, timeframe, volatility, news proximity, regime and direction.
   Confidence is descriptive (a count of confluences), never a probability.
8. **Say the data limits.** Yahoo GC=F is futures, not spot, with an assumed spread and no usable volume.
   M15/M5 are only 60 days deep (the worker archives them every 6 hours).

## Strategy league
Every catalog strategy keeps a pretend account on live candles from the start date in `config/league.yaml`
(`app/strategy/league.py`, run each worker pass). It sends phone reminders: "rules met" entries and "setting up"
heads-ups. A strategy is "ready" after 30 closed trades that pass the acceptance rules. A new strategy joins by being
added to the catalog and `config/strategies.yaml` with a version.

## Changing what trades
Making any strategy the live one, or changing risk rules, needs the owner's explicit approval first.
Research and advice-only views do not.

## Checks before merging
From `gold-app/`, run:
- `ruff check .`
- `mypy app`
- `pytest -q`, with SQLite and also with `TEST_DATABASE_URL` set for Postgres.
