#!/usr/bin/env bash
# Stops every bot until the next start-trading.sh or restart of the laptop. Open demo trades keep their stop and target.
set -euo pipefail
systemctl --user stop trading-watcher trading-heartbeat trading-dashboard gold-app-api gold-app-worker
echo "Stopped. They start again on the next restart of the laptop (or: bash linux/start-trading.sh)."
