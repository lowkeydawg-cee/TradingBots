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
| Stop new orders | dashboard Pause button, or set `TRADING_ENABLED=false` and restart the worker |
| Close every demo position | `POST /trades/flatten-paper?confirm=true` |

The worker runs four steps each pass: market data, news windows, signal, monitoring. One failing step is logged and
the next pass retries; data problems produce NO_TRADE, never an exception that stops the loop.

If the monitoring step logs `daily_loss_limit` or a reconciliation fails, no new orders are placed until the cause is
cleared (the next day, or a clean reconciliation).

## On the laptop (always on)

`pairs-bot/linux/setup.sh` installs two user services next to the other bots and starts them at boot:

| Service | What |
|---|---|
| `gold-app-api` | the dashboard, `http://localhost:8010/` (phone: `http://<laptop>:8010/` over Tailscale) |
| `gold-app-worker` | one pass every 5 minutes; writes `data/worker_heartbeat.txt` after each pass |

`pairs-bot/heartbeat.py` sends a phone alert when that file goes quiet for 20 minutes. The nightly update
(`pairs-bot/linux/auto-update.sh`) runs this app's tests on the new version first and keeps the old version if any fail.
Logs: `journalctl --user -u gold-app-worker -f`.

## Dashboard

Tabs: Market (chart, Analyze now, Decide & journal, Pause/Resume, Close all, positions, news windows), Journal, Tests
(past-prices test and robustness check on long Yahoo futures history or Stooq spot), Evidence (the finish line in
`config/evidence.yaml`) and Safety. It refreshes every 30 seconds.

Password: `GOLD_APP_PASSWORD` in this `.env`, or `DASHBOARD_PASSWORD` from `pairs-bot/.env` when this one is empty.
The browser asks once (any user name). Without a password the dashboard only opens on the laptop itself.

## Phone alerts

`NTFY_TOPIC` (and optionally `NTFY_SERVER`) in this `.env`, or borrowed from `pairs-bot/.env`. Alerts: every BUY/SELL
proposal, each demo position closed, the daily loss limit, the 4-losses pause, a failing worker step (at most once
per 6 hours per step) and the worker starting.
