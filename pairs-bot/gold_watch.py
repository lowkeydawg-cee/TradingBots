"""Runs the gold desk: fresh advice on every timeframe as each candle closes, checks old advice, sends alerts.

    python gold_watch.py                  # runs until you close it (start-trading.bat starts it for you)
    python gold_watch.py --once           # one pass, then exit (good for a quick check)
    python gold_watch.py --source sim     # offline, simulated prices
    python gold_watch.py --resume 1h      # resume a timeframe paused after 4 losses in a row

Prices: spot gold (XAU/USD) when OANDA_TOKEN is in .env (a free OANDA practice account), else GLD from Alpaca
when your Alpaca paper keys are in .env, else simulated. Alerts go to your phone through ntfy (NTFY_TOPIC in .env):
  - a new BUY or SELL scored 75 or more ("high confidence"; never "guaranteed")
  - a timeframe paused after 4 losses in a row, and when it resumes
  - a big US announcement (Fed, inflation, jobs) due within the hour
Writes only to gold.db (GOLD_DB_PATH). Demo money: no orders are placed. Not financial advice.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from pathlib import Path

import gold as g
from notify import Notifier

log = logging.getLogger("gold")
HERE = Path(__file__).resolve().parent


def db_path() -> str:
    return os.environ.get("GOLD_DB_PATH", str(HERE / "gold.db"))


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(HERE / ".env")
    except ImportError:
        pass


class GoldDesk:
    def __init__(self, conn, source, notifier: Notifier | None = None, timeframes=tuple(g.TIMEFRAMES),
                 fetch_news: bool = True) -> None:
        self.conn, self.source = conn, source
        self.notifier = notifier or Notifier(prefix="gold")
        self.timeframes = tuple(timeframes)
        self.fetch_news = fetch_news
        self.last_news = self.last_calendar = 0.0
        self.last_advice: dict[str, float] = {}

    # -- news and calendar ------------------------------------------------------------------------
    def refresh_news(self, now: float) -> None:
        if not self.fetch_news:
            return
        if now - self.last_calendar >= 1800:
            try:
                events = g.parse_calendar(g.fetch_json(g.CALENDAR_URL))
                self.conn.executemany("INSERT OR REPLACE INTO gold_events VALUES (?,?,?,?,?)",
                                      [(e["ts"], e["title"], e["impact"], e["forecast"], e["previous"]) for e in events])
                self.last_calendar = now
            except Exception as exc:
                log.warning("economic calendar unavailable: %s", exc)
        if now - self.last_news >= 900:
            try:
                news = g.parse_news(g.fetch_text(g.NEWS_URL))
                self.conn.executemany("INSERT OR IGNORE INTO gold_news VALUES (?,?,?,?)",
                                      [(n["ts"], n["title"], n["link"], n["mood"]) for n in news])
                self.conn.execute("DELETE FROM gold_news WHERE ts < ?", (now - 7 * 86400,))
                self.last_news = now
            except Exception as exc:
                log.warning("gold news unavailable: %s", exc)

    def events(self) -> list[dict]:
        return [dict(zip(("ts", "title", "impact", "forecast", "previous"), r))
                for r in self.conn.execute("SELECT ts, title, impact, forecast, previous FROM gold_events ORDER BY ts")]

    def news(self) -> list[dict]:
        return [dict(zip(("ts", "title", "link", "mood"), r))
                for r in self.conn.execute("SELECT ts, title, link, mood FROM gold_news ORDER BY ts DESC LIMIT 200")]

    # -- one pass ---------------------------------------------------------------------------------
    async def step(self, now: float | None = None) -> list[str]:
        now = now or time.time()
        self.refresh_news(now)
        events, mood = self.events(), g.news_mood(self.news(), now)
        alerts: list[str] = []
        for e in events:
            if e["impact"] == "High" and now <= e["ts"] <= now + 3600 and g.once(self.conn, f"event-{e['ts']}-{e['title']}", now):
                alerts.append(f"Heads up: {e['title']} (US) in {int((e['ts'] - now) // 60)} min. "
                              "Gold can jump either way; the bot stands aside around it.")
        for tf in self.timeframes:
            try:
                df = await asyncio.to_thread(self.source.candles, tf, g.BARS)
            except Exception as exc:
                log.warning("gold %s prices unavailable: %s", tf, exc)
                continue
            if df.empty:
                continue
            g.save_bars(self.conn, tf, self.source.name, df)
            for aid, res, r in g.evaluate(self.conn, tf, self.source.name, df):
                log.info("gold %s advice %s finished: %s (%+.2fR)", tf, aid, res, r)
            closed = (df.index[-1] + g.pd.Timedelta(minutes=g.TIMEFRAMES[tf])).timestamp()
            if self.last_advice.get(tf) == closed:
                continue                                        # no new candle since last pass
            self.last_advice[tf] = closed
            event = g.next_event(events, now, tf)
            probe = g.advise(df, tf, self.source.name, mood, event)
            paused, note = g.guard(self.conn, tf, now, probe.score)
            if note:
                alerts.append(note)
            advice = g.advise(df, tf, self.source.name, mood, event, paused) if paused else probe
            if g.save_advice(self.conn, advice) and advice.action != "WAIT" and advice.score >= g.HIGH_SCORE:
                alerts.append(f"Gold {tf}: {advice.action} near {advice.price:,.2f}, score {advice.score} "
                              f"(high confidence, not guaranteed). Stop {advice.stop:,.2f}, target {advice.target:,.2f}. "
                              f"{advice.reasons[0]}.")
        self.conn.execute("INSERT OR REPLACE INTO gold_heartbeat VALUES (1, ?, ?, ?)",
                          (now, self.source.name, json.dumps({"timeframes": list(self.timeframes)})))
        self.conn.commit()
        for text in alerts:
            await self.notifier.send(text)
        return alerts


async def run(args) -> None:
    _load_env()
    conn = g.connect(args.db or db_path())
    if args.resume:
        g.request_resume(conn, args.resume)
        conn.commit()
        print(f"Gold {args.resume} will resume on the next pass.")
        return
    source = g.SimGold() if args.source == "sim" else g.source_from_env()
    from config import load_settings
    try:
        notifier = Notifier.from_settings(load_settings(), "gold")
    except Exception:
        notifier = Notifier(prefix="gold", ntfy_topic=os.environ.get("NTFY_TOPIC", ""))
    desk = GoldDesk(conn, source, notifier, fetch_news=args.source != "sim")
    log.info("gold desk on %s prices, timeframes %s", source.name, ", ".join(desk.timeframes))
    while True:
        for line in await desk.step():
            log.info("alert: %s", line)
        if args.once:
            break
        await asyncio.sleep(args.every)
    conn.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Gold desk: real-time gold advice with a score, demo track record and alerts")
    ap.add_argument("--source", choices=("auto", "sim"), default="auto")
    ap.add_argument("--every", type=float, default=60.0, help="seconds between passes")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--resume", choices=list(g.TIMEFRAMES))
    ap.add_argument("--db")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
