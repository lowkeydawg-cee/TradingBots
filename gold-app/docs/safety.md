# Safety

Every rule below has a test in `tests/safety/test_safety_rules.py`. If one fails, nothing ships.

| Rule | Where |
|---|---|
| Research mode is the default | `settings.py` |
| Live mode refused: "Live trading is intentionally disabled in Version 1." | `validate_startup`, `LiveTradingDisabledError` |
| Paper mode needs `DEMO_TRADING` exactly `true`, or startup fails | `validate_startup`, `execution/base.require_demo` |
| Only `api-fxpractice.oanda.com` is accepted as a broker host | `validate_startup`, `oanda_adapter.practice_client` |
| No withdrawal, transfer, funding or key-management code | test scans the source |
| Kill switch `TRADING_ENABLED=false` blocks orders, keeps monitoring | `risk_engine`, `require_enabled` |
| Daily loss, trades per day, open positions, spread, quote age, candle age | `risk_engine`, `config/risk.yaml` |
| News blackout windows (NFP, rollover, weekly reopen, calendar events) | `risk/news_blackout.py` |
| Every order has a stop on the correct side | `OrderRequest` schema and risk engine |
| Size from fixed dollar risk ($50), rounded DOWN to 0.01 oz, capped; OANDA rounds down to whole ounces | `risk/position_sizing.py` |
| Idempotent client order ids; duplicates refused and logged | `execution/idempotency.py`, `signal_worker.place` |
| Reconciliation; a failed one blocks new orders | `execution/order_reconciliation.py` |
| Emergency flatten closes demo positions only | `monitoring_worker.flatten_paper`, `POST /trades/flatten-paper?confirm=true` |
| AI output must pass strict JSON validation and can only confirm or veto | `schemas.parse_ai_proposal`, `reviewer_agent.ai_check` |
| Secrets never logged (tokens, passwords, Authorization headers, URL passwords) | `logging_config.scrub` |
| Pause after 4 losing demo trades in a row, for 6 candles after the last loss (backtests too) | `risk_engine.streak_pause_until`, `backtesting/engine.py`, `config/risk.yaml` |
| Dashboard pause switch stops new orders; no page can turn trading on | `POST /api/control/pause`, `Controls`, `risk_engine` |
| Dashboard needs a password from other devices; without one it answers this machine only | `api/auth.py` |
| Buttons (POST) need the page's own `X-Requested-With: gold-app` header | `api/auth.py` |
| The ntfy topic and the password are never logged or shown | `notify.py`, `Settings.safe_summary` |
