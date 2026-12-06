# Notes for Claude Code on Saint's laptop

This folder holds Saint's trading bots: the gold desk, the pairs watcher, the long-only strategies, the risk
layer and the dashboard. **Demo and paper money only.** Never place, enable or suggest a real-money order.

## Who does what
- **The cloud project builds.** New features and fixes arrive as pull requests on GitHub (lowkeydawg-cee/TradingBots).
  The cloud merges them itself once every test passes; Saint decides only changes to how a bot trades or its risk rules.
- **The laptop updates itself every night** (03:17, `linux/auto-update.sh`, timer `trading-update`): it tests the newest
  main in a separate folder first and keeps the last good version if a test fails, with a phone alert either way.
- **This laptop runs and tests.** Your job here: pull the latest main, install, restart, read the logs, run the tests
  and the past-prices checks on real data, and report numbers and errors back to Saint. If something needs new code,
  describe the problem and the evidence (command, output, file:line) so the cloud project can fix it. Don't rewrite
  features here.

## Everyday commands (Ubuntu)
```bash
git pull origin main && bash linux/setup.sh         # update, install, restart everything (safe to repeat)
bash linux/start-trading.sh                          # restart all bots after changing .env
journalctl --user -u gold-desk -n 100                # recent gold desk log (also: trading-watcher, trading-heartbeat, trading-dashboard)
.venv/bin/python progress.py                         # where each bot stands on the ladder
.venv/bin/python gold_validate.py                    # replay the gold advice over past real gold (free Yahoo prices)
.venv/bin/python -m pytest -q                        # the automated tests
bash linux/auto-update.sh                            # update now, tested first (log: logs/auto-update.log)
```
The Progress page is http://localhost:8501/Progress and the Gold desk page is http://localhost:8501/Gold_desk.

## Rules
- The watcher runs **watch-only** (Saint's choice, 2026-12-06): it grades pairs and long-only signals and journals
  them, but opens no new demo trades; open ones still close by their rules. Only Saint turns it off (`WATCH_ONLY=false`).
- Never commit or print `.env`, and never ask Saint to paste keys into chat. He edits `.env` himself.
- No Claude credit on GitHub: commit as Saint's account, with no Co-Authored-By lines.
- After `gold_validate.py` or a long-only/pairs replay, record the result on the ladder:
  `.venv/bin/python progress.py --record-test <gold|pairs|longonly> "<what was tested>" --trades N --usd X`
  (gold_validate.py records itself.)
- Never call a trade "guaranteed". Past results don't promise future ones.
