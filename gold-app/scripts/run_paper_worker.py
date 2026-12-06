"""The worker loop: market data -> news windows -> signal -> monitoring, once per candle.

    python scripts/run_paper_worker.py            # loops until stopped
    python scripts/run_paper_worker.py --once     # one pass, then exit (cron or tests)

Research mode (the default) decides and journals but never places an order. Paper mode needs TRADING_MODE=paper
and DEMO_TRADING=true, and places DEMO orders only while TRADING_ENABLED=true.
"""

from __future__ import annotations

import argparse
import signal
import time
from datetime import UTC, datetime
from typing import Any

import _bootstrap  # noqa: F401

from app.container import Container, build
from app.logging_config import configure_logging, get_logger
from app.settings import Settings
from app.workers import market_worker, monitoring_worker, news_worker, signal_worker

log = get_logger("paper_worker")
_stop = False


def one_pass(c: Container) -> dict[str, Any]:
    out: dict[str, Any] = {"time": datetime.now(UTC).isoformat()}
    for name, fn in (("market", market_worker.run_once), ("news", news_worker.run_once),
                     ("signal", signal_worker.run_once), ("monitoring", monitoring_worker.run_once)):
        try:
            out[name] = fn(c)
        except Exception as exc:  # one failing step must not kill the loop; the next pass tries again
            log.error("worker_step_failed", step=name, error=f"{type(exc).__name__}: {exc}"[:300])
            out[name] = {"error": type(exc).__name__}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=int, default=300, help="seconds between passes (default 300)")
    a = ap.parse_args()
    s = Settings()
    configure_logging(s.log_level, s.log_json)
    c = build(s, create_tables=True)
    log.info("worker_start", **s.safe_summary())

    def _halt(*_: object) -> None:
        global _stop
        _stop = True

    signal.signal(signal.SIGTERM, _halt)
    signal.signal(signal.SIGINT, _halt)
    while True:
        res = one_pass(c)
        log.info("pass_done", decision=(res.get("signal") or {}).get("decision"))
        if a.once or _stop:
            break
        for _ in range(a.every):
            if _stop:
                break
            time.sleep(1)
    log.info("worker_stop")


if __name__ == "__main__":
    main()
