"""The worker loop: market data -> news windows -> league -> signal -> monitoring, once per pass.

    python scripts/run_paper_worker.py            # loops until stopped
    python scripts/run_paper_worker.py --once     # one pass, then exit (cron or tests)

Restart-safe (app/workers/supervisor.py): persisted status and last processed candle, idempotent jobs, retries with
bounded exponential backoff, a pause while data is stale, and a clean STOPPED status on SIGTERM/SIGINT.

Research mode (the default) decides and journals but never places an order. Demo orders need TRADING_MODE=paper,
DEMO_TRADING=true, TRADING_ENABLED=true AND a second data source that agrees (otherwise: "Single-source mode:
research only. Paper execution disabled."). This program has no live-trading path.
"""

from __future__ import annotations

import argparse
import signal
import time

import _bootstrap  # noqa: F401

from app import reminders
from app.backtesting import forward
from app.container import build
from app.context import verification
from app.logging_config import configure_logging, get_logger
from app.settings import Settings
from app.strategy import league
from app.workers import context_worker, market_worker, monitoring_worker, news_worker, signal_worker
from app.workers.supervisor import Supervisor

log = get_logger("paper_worker")
_stop = False

STEPS = [("market", market_worker.run_once), ("archive", market_worker.archive), ("news", news_worker.run_once),
         ("league", league.run_once), ("verify", verification.run_once), ("signal", signal_worker.run_once),
         ("context", context_worker.run_once), ("forward", forward.run_once), ("forward_leaders", forward.run_leaders),
         ("forward_candidates", forward.run_candidates),
         ("reminder_replies", reminders.run_once),
         ("monitoring", monitoring_worker.run_once)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=int, default=300, help="seconds between passes (default 300)")
    a = ap.parse_args()
    s = Settings()
    configure_logging(s.log_level, s.log_json)
    c = build(s, create_tables=True)
    log.info("worker_start", **s.safe_summary())
    sup = Supervisor(c, STEPS)
    resume = sup.start()
    c.notifier.send("Gold app worker started", f"Mode {s.mode.value}, {s.granularity.value} candles, "
                    f"new demo orders {'allowed' if s.orders_allowed else 'off'}"
                    f"{', recovering after an unclean stop' if resume['recovering'] else ''}.", priority="low")

    def _halt(*_: object) -> None:
        global _stop
        _stop = True

    signal.signal(signal.SIGTERM, _halt)
    signal.signal(signal.SIGINT, _halt)
    try:
        while True:
            res = sup.one_pass()
            log.info("pass_done", status=res.get("worker_status"), state=(res.get("signal") or {}).get("state"))
            if a.once or _stop:
                break
            for _ in range(a.every):
                if _stop:
                    break
                time.sleep(1)
    finally:
        sup.stop()      # a clean stop is recorded, so the next start is not treated as a crash recovery
    log.info("worker_stop")


if __name__ == "__main__":
    main()
