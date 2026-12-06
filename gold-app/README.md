# Gold desk (Version 1): research and demo trading for XAU/USD

A research and paper-trading application for **gold only** (`XAU_USD`). It collects prices, analyses them with
a small team of rule-based "agents", proposes trades with a stop and a target (or says **NO_TRADE**), backtests the
strategy with costs, and can place **demo** orders. Every decision, including every NO_TRADE, is written to a journal.

**It cannot trade real money.** `TRADING_MODE=live` is refused with
"Live trading is intentionally disabled in Version 1." There is no withdrawal, transfer, funding or API-key code.

Nothing here predicts the future. A score is how strongly the agents agree, not a chance of profit. A backtest that
passes is a reason to paper trade, never a promise.

## Quick start without Docker (SQLite)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # then set DATABASE_URL=sqlite:///./data/gold.db
make check                      # ruff + mypy + the tests
python scripts/run_backtest.py --granularity D        # downloads free Yahoo prices (GC=F)
python scripts/run_paper_worker.py --once             # one decision, written to the journal
uvicorn app.main:app --port 8000                      # interactive dashboard at http://127.0.0.1:8000
```

## Quick start with Docker (PostgreSQL)

```bash
cp .env.example .env
docker compose up -d --build    # db + api (port 8000, this machine only) + worker
```

## The dashboard

A live page (no page reloads, refreshes every 30 seconds) with a zoomable candle chart, Analyze now, Pause/Resume,
Close all, the journal, past-prices tests and a robustness check you run from the page, the finish line, and the
safety log. It needs a password from any other device (`GOLD_APP_PASSWORD`, see docs/operations.md). On Saint's
laptop it runs always on port 8010, installed by `pairs-bot/linux/setup.sh`.

Rules added in 1.1: after 4 losing demo trades in a row, new orders pause for 6 candles (backtests apply the same
rule); phone alerts through ntfy; this week's high-impact US events feed the news windows.

## Modes

| Mode | Set | What happens |
|---|---|---|
| research (default) | nothing | analyse, backtest, journal; no order code is even built |
| paper | `TRADING_MODE=paper`, `DEMO_TRADING=true` | also places demo orders while `TRADING_ENABLED=true` |
| live | `TRADING_MODE=live` | refused at startup |

`TRADING_ENABLED=false` is the kill switch: no new orders, monitoring continues.

## Where things are

- `app/agents`: market context, technical, news, strategy, debate and reviewer agents
- `app/risk`: the deterministic risk engine; nothing else can approve an order
- `app/execution`: the paper executor (default) and an optional OANDA **practice** executor
- `app/backtesting`: next-open fills, stop-first, costs, walk-forward, look-ahead checks
- `config/*.yaml`: risk limits, instrument, news blackout windows
- `docs/`: [architecture](docs/architecture.md), [safety](docs/safety.md), [setup](docs/setup.md),
  [backtesting](docs/backtesting.md), [operations](docs/operations.md)
