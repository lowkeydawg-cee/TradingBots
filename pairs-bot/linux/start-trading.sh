#!/usr/bin/env bash
# Restarts every bot (after a change to .env or a git pull) and opens the Progress page. Run linux/setup.sh once first.
set -euo pipefail
systemctl --user restart trading-watcher trading-heartbeat trading-dashboard gold-app-api gold-app-worker
sleep 6
systemctl --user --no-pager --plain list-units 'trading-*' 'gold-app-*' | head -10
command -v xdg-open >/dev/null && xdg-open http://localhost:8501/Progress >/dev/null 2>&1 || true
