# Architecture

```
prices (Yahoo GC=F | OANDA practice | CSV)
   -> CandleService -> candles table
   -> SignalEngine: market_context, technical, news, strategy agents -> debate -> reviewer (+ optional AI check)
   -> TradeProposal (BUY / SELL / NO_TRADE, strict Pydantic)
   -> RiskEngine (every rule, every failure listed) -> RiskDecision (units, risk, client order id)
   -> Executor (paper, or OANDA practice) -> orders / positions tables
   -> monitoring: stops/targets, daily loss, reconciliation
   -> journal (decisions table) and reports
```

- **One container** (`app/container.py`) builds every part from `Settings`, so API, workers and scripts agree.
  The executor is only built in paper mode; in research mode it is `None`.
- **Decisions happen on closed candles only.** The proposal id is derived from the candle time and strategy, and the
  client order id from the proposal, so a restart or retry cannot trade the same candle twice.
- **Agents are deterministic.** The optional AI reviewer can only confirm the exact proposal or veto it. Its output
  must parse as strict JSON into `TradeProposal`; anything else becomes NO_TRADE. The risk engine checks again.
- **Same strategy code** (`strategy/gold_breakout.py`) runs in backtests and live decisions.
- **Storage**: SQLAlchemy 2 models in `domain/models.py`, repositories in `storage/repositories.py`, Alembic
  migrations in `storage/migrations`. PostgreSQL in Docker; SQLite works for a single machine.

## Changes from the brief's layout

- `market_data/yahoo_adapter.py` and `market_data/synthetic.py` were added. OANDA does not serve Rwanda, so free
  Yahoo prices are the default and OANDA practice is optional.
- `app/container.py` was added for wiring, and `app/web/templates/` for the dashboard.
- Indicators use pandas and numpy directly: pandas-ta does not install cleanly on current Python and numpy.
