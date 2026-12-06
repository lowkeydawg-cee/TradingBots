#!/usr/bin/env bash
# Puts all your keys into .env in one go, checks them, and restarts the bots.
#
#   cd ~/TradingBots/pairs-bot && bash linux/set-keys.sh
#
# Press Enter on any question to keep what's already there (or skip it). Secrets are typed hidden and never shown.
# Your keys only go into .env on this laptop (readable by you only). Run it again any time to change one.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] || cp .env.example .env
chmod 600 .env

get() { grep -E "^$1=" .env | head -1 | cut -d= -f2- | sed 's/[[:space:]]*#.*$//; s/[[:space:]]*$//' || true; }
put() {   # key, value: replaces the line (keeping no comment) or adds it
  local k=$1 v=$2 tmp
  tmp=$(mktemp)
  if grep -qE "^$k=" .env; then
    awk -v k="$k" -v v="$v" 'BEGIN{FS=OFS="="} $1==k && !done {print k "=" v; done=1; next} {print}' .env > "$tmp"
  else
    cat .env > "$tmp"; printf '%s=%s\n' "$k" "$v" >> "$tmp"
  fi
  cat "$tmp" > .env; rm -f "$tmp"
}
is_set() { local v; v=$(get "$1"); [ -n "$v" ] && [[ "$v" != *"..."* ]]; }
ask() {   # key, question, hidden(0/1)
  local k=$1 q=$2 hide=${3:-0} now="not set" v
  is_set "$k" && now="already set"
  if [ "$hide" = 1 ]; then read -rsp "  $q [$now, Enter keeps it]: " v; echo; else read -rp "  $q [$now, Enter keeps it]: " v; fi
  v=$(printf '%s' "$v" | tr -d '[:space:]')
  [ -n "$v" ] && put "$k" "$v" && echo "    saved"
  return 0
}

echo "1/5 OANDA practice account (optional: broker demo trades for gold)"
echo "    Gold prices already come free from Yahoo, no account needed. OANDA isn't open in every country"
echo "    (not in Rwanda): if oanda.com sends you elsewhere, just press Enter."
ask OANDA_TOKEN "OANDA API token" 1
if is_set OANDA_TOKEN; then
  put OANDA_ENV practice
  put GOLD_SOURCE oanda-demo
  ID=$(curl -fsS -H "Authorization: Bearer $(get OANDA_TOKEN)" https://api-fxpractice.oanda.com/v3/accounts 2>/dev/null |
       python3 -c 'import json,sys; a=json.load(sys.stdin).get("accounts") or [{}]; print(a[0].get("id",""))' 2>/dev/null || true)
  if [ -n "$ID" ]; then
    is_set OANDA_ACCOUNT_ID || put OANDA_ACCOUNT_ID "$ID"
    echo "    token works: practice account $(get OANDA_ACCOUNT_ID). Gold demo trading is on."
  else
    echo "    WARNING: OANDA didn't accept that token. Check it's from the Demo (practice) account, then run this again."
  fi
fi

echo "2/5 Phone alerts (ntfy app)"
if ! is_set NTFY_TOPIC; then
  put NTFY_TOPIC "gold-$(tr -dc 'a-z0-9' </dev/urandom | head -c 16)"
  echo "    made you a private topic"
fi
echo "    In the ntfy phone app tap + and subscribe to:  $(get NTFY_TOPIC)"

echo "3/5 Dashboard password (asked when you open the dashboard on your phone)"
ask DASHBOARD_PASSWORD "Choose a password" 1

echo "4/5 Laptop-down alert (optional)"
echo "    healthchecks.io > sign up free > Add Check (period 10 min, grace 30 min) > copy the https://hc-ping.com/... link"
ask HEALTHCHECK_URL "Ping link"

echo "5/5 Alpaca paper keys (optional: US stocks for the pairs bot; crypto works without them)"
echo "    app.alpaca.markets > Paper Trading > API Keys > Generate New Keys"
ask ALPACA_API_KEY "Alpaca paper API key ID (starts with PK)"
ask ALPACA_SECRET_KEY "Alpaca paper secret key" 1

echo
echo "Restarting the bots with the new keys..."
if grep -Eq '^ALPACA_API_KEY=[A-Za-z0-9]{10,}' .env; then
  sed -i 's| --universe crypto||' "$HOME/.config/systemd/user/trading-watcher.service" 2>/dev/null || true
  systemctl --user daemon-reload
fi
systemctl --user restart trading-watcher trading-heartbeat trading-dashboard gold-app-api gold-app-worker
if is_set NTFY_TOPIC; then
  curl -fsS -d "Trading bots: phone alerts work. Demo money only." "https://ntfy.sh/$(get NTFY_TOPIC)" >/dev/null 2>&1 &&
    echo "Sent a test alert to your phone." || echo "Couldn't send the test alert (no internet?)."
fi
echo "Done. Open http://localhost:8501/Progress (or on your phone through Tailscale)."
