"""Phone alert when the watcher or the gold app's worker stops, and again when it's back.

The bots can't warn you that they died, so this small separate process checks their databases:
if the last check is older than ``--stale`` minutes (``--gold-stale`` for gold) it sends one alert
(ntfy / Telegram, as set in .env), and one more when it resumes. linux/setup.sh runs it as a service.

If the whole laptop sleeps, this process sleeps too. For that, set HEALTHCHECK_URL in .env to a free
healthchecks.io check: every check that finds a bot running pings it, and healthchecks.io alerts your
phone when the pings stop.

    python heartbeat.py                 # check every 10 minutes, alert after 45 minutes of silence
    python heartbeat.py --once          # one check, print the state, exit
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sqlite3
import time
from pathlib import Path

log = logging.getLogger("heartbeat")


def last_scan(path: str) -> float | None:
    if not path or not Path(path).is_file():
        return None
    conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    try:
        return conn.execute("SELECT MAX(ts) FROM opportunities").fetchone()[0]
    except sqlite3.OperationalError:
        return None
    finally:
        conn.close()


def gold_app_or_desk_seen(path: str) -> float | None:
    """The gold app's worker (every 5 minutes) or, on a machine still running it, the retired gold desk."""
    import progress
    times = [t for t in (progress.gold_app_seen(), gold_seen(path)) if t is not None]
    return max(times) if times else None


def gold_seen(path: str) -> float | None:
    """When the retired gold_watch.py last checked the market (it did every minute while running)."""
    if not path or not Path(path).is_file():
        return None
    conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    try:
        row = conn.execute("SELECT ts FROM gold_heartbeat WHERE id = 1").fetchone()
        return row[0] if row else None
    except sqlite3.OperationalError:
        return None
    finally:
        conn.close()


class Heartbeat:
    """Remembers whether it already warned, so one outage is one alert, not one every check."""

    def __init__(self, path: str, notifier, stale_minutes: float = 45, reader=None,
                 label: str = "Trading watcher") -> None:
        self.path, self.notifier, self.stale = path, notifier, stale_minutes * 60
        self.reader, self.label = reader or last_scan, label
        self.down = False
        self.started = time.time()          # a fresh start gets the same grace before "never scanned" counts

    async def check(self, now: float | None = None) -> str:
        now = now or time.time()
        last = self.reader(self.path)
        age = now - (last if last is not None else self.started)
        if age > self.stale:
            ago = "has never scanned" if last is None else f"last scanned {age / 60:.0f} minutes ago"
            if not self.down:
                self.down = True
                await self.notifier.send(f"{self.label} stopped: it {ago}. Demo trades are not being "
                                         "recorded. Restart: bash linux/start-trading.sh (and keep the laptop awake).")
            return f"DOWN ({ago})"
        if self.down:
            self.down = False
            await self.notifier.send(f"{self.label} is scanning again.")
        return "waiting for the first scan" if last is None else f"ok (last scan {age / 60:.0f} minutes ago)"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--every", type=float, default=10, help="minutes between checks")
    ap.add_argument("--stale", type=float, default=45, help="minutes without a scan before alerting")
    ap.add_argument("--gold-stale", type=float, default=20, help="minutes without a gold app worker pass before alerting")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--db", help="database (default: the bot's)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")
    from config import ConfigError, load_settings
    from notify import Notifier
    try:
        cfg = load_settings()
    except ConfigError:
        cfg = load_settings(mode="sim")
    notifier = Notifier.from_settings(cfg, prefix="trading")
    if not notifier.enabled:
        log.warning("no NTFY_TOPIC (or Telegram) in .env: alerts only show in this window")
    import os
    import progress
    hb = Heartbeat(args.db or cfg.db_path, notifier, args.stale)
    gold_hb = Heartbeat(progress.paths()["gold"], notifier, args.gold_stale, reader=gold_app_or_desk_seen,
                        label="Gold app worker")
    watchdog = os.environ.get("HEALTHCHECK_URL", "")

    async def loop() -> None:
        while True:
            states = [await hb.check(), await gold_hb.check()]
            log.info("watcher %s; gold app %s", *states)
            if watchdog and any(s.startswith("ok") for s in states):
                progress.ping(watchdog)       # the outside watchdog alerts your phone when these pings stop
            if args.once:
                return
            await asyncio.sleep(args.every * 60)

    asyncio.run(loop())


if __name__ == "__main__":
    main()
