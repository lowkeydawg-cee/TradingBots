# Operations

| Task | Command |
|---|---|
| Health (exit 1 if unsafe or DB down) | `python scripts/health_check.py` or `GET /health` |
| One worker pass | `python scripts/run_paper_worker.py --once` |
| Run the worker continuously | `python scripts/run_paper_worker.py --every 300` |
| Latest decisions | `GET /signals` |
| Positions / orders | `GET /trades/positions`, `GET /trades/orders` |
| Safety log | `GET /reports/safety` |
| Paper vs backtest drift | `GET /reports/performance` |
| Stop new orders | set `TRADING_ENABLED=false` and restart the worker |
| Close every demo position | `POST /trades/flatten-paper?confirm=true` |

The worker runs four steps each pass: market data, news windows, signal, monitoring. One failing step is logged and
the next pass retries; data problems produce NO_TRADE, never an exception that stops the loop.

If the monitoring step logs `daily_loss_limit` or a reconciliation fails, no new orders are placed until the cause is
cleared (the next day, or a clean reconciliation).
