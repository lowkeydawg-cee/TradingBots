#!/usr/bin/env bash
# One-time setup on an Ubuntu laptop or PC: runs every bot and the gold app in the background, restarts them if they crash,
# starts them again after a reboot, and (if you say yes) stops the laptop from sleeping.
#
#   cd ~/TradingBots/pairs-bot && bash linux/setup.sh
#
# Safe to run again (after a git pull, say): it keeps your .env and just refreshes everything else.
# SETUP_QUIET=1 asks no questions (the nightly update uses it).
# Demo money only. Nothing here sends a real-money order.
set -euo pipefail
cd "$(dirname "$0")/.."
APP=$(pwd)
UNITS="$HOME/.config/systemd/user"

GOLD=$(cd "$APP/../gold-app" && pwd)
SERVICES="trading-watcher trading-heartbeat trading-dashboard gold-app-api gold-app-worker"

echo "==> 1/5 Python packages"
if ! python3 -m venv --help >/dev/null 2>&1 || ! python3 -c "import ensurepip" 2>/dev/null; then
  echo "    installing python3-venv (asks for your password)"
  sudo apt-get install -y -qq python3-venv python3-pip
fi
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements-dev.txt     # the bots plus the test tools
[ -x "$GOLD/.venv/bin/python" ] || python3 -m venv "$GOLD/.venv"   # the gold app has its own packages
"$GOLD/.venv/bin/python" -m pip install -q --upgrade pip
"$GOLD/.venv/bin/python" -m pip install -q -e "$GOLD[dev]"

echo "==> 2/5 Settings (.env)"
if [ ! -f .env ]; then
  cp .env.example .env
  echo "    created .env from .env.example: add your keys to it (see the steps at the end)"
fi
chmod 600 .env
if [ ! -f "$GOLD/.env" ]; then      # research mode (advice only), free Yahoo prices, a database file: no server needed
  sed -e 's|^DATABASE_URL=postgresql.*|DATABASE_URL=sqlite:///./data/gold.db|' "$GOLD/.env.example" > "$GOLD/.env"
  echo "    created gold-app/.env (research mode). The dashboard password and phone alerts come from this .env"
fi
chmod 600 "$GOLD/.env"
mkdir -p "$GOLD/data"

echo "==> 3/5 Background services"
WATCH_ARGS="--source alpaca"
grep -Eq '^ALPACA_API_KEY=[A-Za-z0-9]{10,}' .env || WATCH_ARGS="--source alpaca --universe crypto"
mkdir -p "$UNITS"
unit() {   # name, description, command[, folder]
  cat > "$UNITS/$1.service" <<UNIT
[Unit]
Description=$2
After=network-online.target

[Service]
WorkingDirectory=${4:-$APP}
ExecStart=$3
Restart=always
RestartSec=30
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=default.target
UNIT
}
unit trading-watcher   "Trading watcher (demo shadow trades)"  "$APP/.venv/bin/python watcher.py $WATCH_ARGS"
unit trading-heartbeat "Trading heartbeat (phone alerts)"      "$APP/.venv/bin/python heartbeat.py"
unit trading-dashboard "Trading dashboard on port 8501"        "$APP/.venv/bin/python -m streamlit run app.py --server.port 8501 --server.headless true"
# The gold app: dashboard on port 8010 (every address, IPv4 and IPv6, so the phone reaches it over Tailscale;
# without a password it only answers this laptop) and the worker that decides once per candle.
unit gold-app-api      "Gold app dashboard on port 8010"       "$GOLD/.venv/bin/uvicorn app.main:app --host :: --port 8010" "$GOLD"
unit gold-app-worker   "Gold app worker (one decision per candle)" "$GOLD/.venv/bin/python scripts/run_paper_worker.py" "$GOLD"
# Retired: the old gold desk (gold_watch.py, replaced by the gold app) and the temporary preview services
for old in gold-desk gold-app-preview gold-app-preview6; do
  systemctl --user disable --now "$old" >/dev/null 2>&1 || true
  rm -f "$UNITS/$old.service"
done
systemctl --user daemon-reload
systemctl --user enable --now $SERVICES
systemctl --user restart $SERVICES
# nightly self-update at 03:17: tests the newest main first, keeps the last good version if anything fails
cat > "$UNITS/trading-update.service" <<UNIT
[Unit]
Description=Trading bots nightly self-update (tested before it is installed)
After=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/bin/env bash $APP/linux/auto-update.sh
UNIT
cat > "$UNITS/trading-update.timer" <<UNIT
[Unit]
Description=Trading bots nightly self-update

[Timer]
OnCalendar=*-*-* 03:17
Persistent=true
RandomizedDelaySec=10min

[Install]
WantedBy=timers.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now trading-update.timer
# keep running after you log out, and start at boot before you log in
loginctl enable-linger "$USER" 2>/dev/null || sudo loginctl enable-linger "$USER"

echo "==> 4/5 Keep the laptop awake"
AWAKE=n
[ -n "${SETUP_QUIET:-}" ] || read -rp "    Stop this laptop from sleeping, also with the lid closed while plugged in? [y/N] " AWAKE
if [[ "${AWAKE,,}" == y* ]]; then
  sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target >/dev/null
  sudo mkdir -p /etc/systemd/logind.conf.d
  printf '[Login]\nHandleLidSwitch=ignore\nHandleLidSwitchExternalPower=ignore\nHandleLidSwitchDocked=ignore\n' |
    sudo tee /etc/systemd/logind.conf.d/trading-bots.conf >/dev/null
  echo "    sleep is off; the lid setting takes effect after the next restart"
  echo "    (undo: sudo systemctl unmask sleep.target suspend.target hibernate.target hybrid-sleep.target"
  echo "           and sudo rm /etc/systemd/logind.conf.d/trading-bots.conf)"
else
  echo "    skipped: Settings > Power > Automatic Suspend > Off does the same by hand"
fi

echo "==> 5/5 Done"
systemctl --user --no-pager --plain list-units 'trading-*' 'gold-app-*' | head -10
cat <<MSG

Running now, and again after every restart:
  Gold app:       http://localhost:8010/           (on your phone: http://$(hostname):8010/ with Tailscale on)
  Progress page:  http://localhost:8501/Progress   (on your phone: http://$(hostname):8501/Progress)
  Restart all:    bash linux/start-trading.sh      Stop all: bash linux/stop-trading.sh
  Live log:       journalctl --user -u gold-app-worker -f
  Self-update:    every night at 03:17, tested first (log: logs/auto-update.log; run now: bash linux/auto-update.sh)

MSG

# Which keys are set, never their values. Gold needs none: it reads free gold prices from Yahoo.
have() {   # "set" only for a real value: empty or an example placeholder such as PK... counts as not set
  local v; v=$(grep -E "^$1=" .env 2>/dev/null | tail -1 | cut -d= -f2-)
  [[ -n "$v" && "$v" != *"..."* ]] && echo "set    " || echo "not set"
}
cat <<MSG
Your keys (bash linux/set-keys.sh sets them all in one go; Enter skips one):
  DASHBOARD_PASSWORD   $(have DASHBOARD_PASSWORD)   needed before opening either dashboard on your phone (the gold app uses it too)
  NTFY_TOPIC           $(have NTFY_TOPIC)   phone alerts
  HEALTHCHECK_URL      $(have HEALTHCHECK_URL)   healthchecks.io, optional: an alert when the laptop itself is down
  ALPACA_API_KEY       $(have ALPACA_API_KEY)   optional: US stock prices for the pairs bot (crypto works without)
  OANDA_TOKEN          $(have OANDA_TOKEN)   optional, and not available in Rwanda: gold works without it
MSG
