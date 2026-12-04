#!/usr/bin/env bash
# Nightly self-update (run by the trading-update timer that linux/setup.sh installs; safe to run by hand).
#
#   1. fetch the newest main from GitHub
#   2. run every automated test on that new version in a separate folder, while the bots keep running
#   3. only if all tests pass: move the bots to the new version, install new packages, restart them
#   4. phone alert (ntfy) either way; on a failure the bots stay on the last good version
#
# It never touches .env, never commits or pushes, and stops if you changed files here by hand.
# Demo money only.
set -uo pipefail
cd "$(dirname "$0")/.."
APP=$(pwd)
REPO=$(git -C "$APP" rev-parse --show-toplevel)
LOG="$APP/logs/auto-update.log"
mkdir -p "$APP/logs"
exec > >(tee -a "$LOG") 2>&1
echo "==> $(date '+%F %T') auto-update"

envval() { grep -E "^$1=" "$APP/.env" 2>/dev/null | tail -1 | cut -d= -f2- | tr -d '"'"'"; }
phone() {   # one short alert to the ntfy topic in .env, if there is one
  local topic server
  topic=$(envval NTFY_TOPIC); server=$(envval NTFY_SERVER); server=${server:-https://ntfy.sh}
  [ -n "$topic" ] && curl -fsS -m 20 -H "Title: Trading bots update" -d "$1" "${server%/}/$topic" >/dev/null || true
  echo "    phone: $1"
}

if [ "${AUTO_UPDATE_DRY_RUN:-}" != 1 ] && [ "$(git -C "$REPO" rev-parse --abbrev-ref HEAD)" != main ]; then
  phone "Update skipped: the laptop is not on the main branch ($(git -C "$REPO" rev-parse --abbrev-ref HEAD))."
  exit 1
fi
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
  phone "Update skipped: files were changed by hand on the laptop. Nothing was overwritten."
  exit 1
fi
git -C "$REPO" fetch -q origin main || { phone "Update skipped: could not reach GitHub."; exit 1; }
OLD=$(git -C "$REPO" rev-parse --short HEAD)
NEW=$(git -C "$REPO" rev-parse --short origin/main)
if [ "$OLD" = "$NEW" ]; then
  echo "    already up to date ($OLD)"
  exit 0
fi
if ! git -C "$REPO" merge-base --is-ancestor HEAD origin/main; then
  phone "Update skipped: main on GitHub was rewritten. Run: git fetch && git reset --hard origin/main, then setup."
  exit 1
fi

# Test the new version in its own folder; the running bots are not touched.
CHECK=$(mktemp -d)
trap 'git -C "$REPO" worktree remove --force "$CHECK/repo" >/dev/null 2>&1; rm -rf "$CHECK"' EXIT
git -C "$REPO" worktree add -q --detach "$CHECK/repo" origin/main
SUB=${APP#"$REPO"}
NEWAPP="$CHECK/repo$SUB"
PY="$APP/.venv/bin/python"
if ! cmp -s "$APP/requirements-dev.txt" "$NEWAPP/requirements-dev.txt" || ! cmp -s "$APP/requirements.txt" "$NEWAPP/requirements.txt"; then
  echo "    new packages: testing them in a separate environment first"
  python3 -m venv "$CHECK/venv" && "$CHECK/venv/bin/python" -m pip install -q -r "$NEWAPP/requirements-dev.txt" \
    || { phone "Update to $NEW not installed: its packages failed to install. Still running $OLD."; exit 1; }
  PY="$CHECK/venv/bin/python"
fi
echo "    testing $NEW"
if ! (cd "$NEWAPP" && "$PY" -m pytest -q -p no:cacheprovider > "$CHECK/tests.txt" 2>&1); then
  tail -40 "$CHECK/tests.txt"
  phone "Update to $NEW NOT installed: tests failed ($(grep -Eo '[0-9]+ failed' "$CHECK/tests.txt" | head -1)). Still running $OLD. Details: logs/auto-update.log"
  exit 1
fi
PASSED=$(grep -Eo '[0-9]+ passed' "$CHECK/tests.txt" | tail -1)

[ "${AUTO_UPDATE_DRY_RUN:-}" = 1 ] && { echo "    dry run: $NEW passed ($PASSED), not installed"; exit 0; }
git -C "$REPO" merge -q --ff-only origin/main || { phone "Update to $NEW failed to apply. Still running $OLD."; exit 1; }
"$APP/.venv/bin/python" -m pip install -q -r "$APP/requirements-dev.txt" || true
systemctl --user restart trading-watcher gold-desk trading-heartbeat trading-dashboard
sleep 20
DOWN=$(for u in trading-watcher gold-desk trading-heartbeat trading-dashboard; do
  systemctl --user is-active -q "$u" || echo "$u"; done)
if [ -n "$DOWN" ]; then
  git -C "$REPO" reset -q --keep "$OLD"
  systemctl --user restart trading-watcher gold-desk trading-heartbeat trading-dashboard
  phone "Update to $NEW rolled back: $(echo $DOWN) would not start. Back on $OLD."
  exit 1
fi
CHANGES=$(git -C "$REPO" log --format='%s' "$OLD..$NEW" | head -5 | sed 's/ (#[0-9]*)$//' | paste -sd ';' -)
phone "Updated to $NEW ($PASSED tests passed): $CHANGES"
