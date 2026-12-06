"""Progress: where each bot stands on the road from "built" to real money, read from the bots' own databases.

    python progress.py                       # print the ladder, alive lights, money and drift checks
    python progress.py --record-test pairs "30 days of crypto" --trades 410 --usd -7015

Five steps, each with a written pass rule (RULES), so "good enough" is decided before the results come in:

    1 Built                      the code exists and its tests pass
    2 Tested on past prices      a past-prices test with 30+ trades that made money after costs
    3 Running live on demo       running now (alive light green) with 10+ finished demo trades
    4 Proven on demo             90+ days on demo, 30+ trades, profit after costs, worst drop under $1,000,
                                 and live results not drifting below the past test
    5 Small real money           never automatic: your decision, only after step 4

The Progress page (pages/0_Progress.py) shows the same thing; heartbeat.py uses ``alive`` to warn your phone.
Nothing here trades or changes a setting. Past results don't promise future ones.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import subprocess
import time
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent

STEPS = ["Built", "Tested on past prices", "Running live on demo", "Proven on demo", "Small real money"]
RULES = {
    "test_min_trades": 30,        # step 2: a past-prices test this big, profitable after costs
    "live_min_trades": 10,        # step 3: finished demo trades while running
    "proven_days": 90,            # step 4
    "proven_min_trades": 30,
    "max_drop_usd": 1000.0,       # step 4: worst fall from a high point, in demo dollars
    "drift_min_trades": 20,       # drift is only judged once live has this many trades
    "drift_win_points": 15.0,     # live win rate this many points under the past test = drifting
}
RULE_TEXT = [
    "The code exists and its automated tests pass.",
    f"A test on past prices with {RULES['test_min_trades']}+ trades made money after costs.",
    f"Running now, with {RULES['live_min_trades']}+ finished demo trades.",
    f"{RULES['proven_days']}+ days on demo, {RULES['proven_min_trades']}+ trades, profit after costs, worst drop "
    f"under ${RULES['max_drop_usd']:,.0f}, and not drifting below the past test.",
    "Never automatic: your decision, after step 4, starting small.",
]

# How long each bot may stay quiet before its light goes red (it writes at least this often while running)
QUIET_MINUTES = {"gold": 15, "pairs": 45, "longonly": 5 * 60}
NAMES = {"gold": "Gold app", "pairs": "Pairs bot", "longonly": "Long-only"}

# Past-prices tests run before this file existed, recorded so the ladder starts from the truth (2026-11-06 runs)
KNOWN_TESTS = [
    ("pairs", "2026-11-06", "30 days of crypto pairs, after costs", 410, -7015.0, None),
    ("longonly", "2026-11-06", "1 year of crypto, 15-minute trend", None, -14100.0, None),
    ("longonly", "2026-11-06", "1 year of crypto, 4-hour breakout", 22, 338.0, None),
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS bot_tests (
    bot TEXT, ts REAL, label TEXT, trades INTEGER, usd REAL, win_rate REAL, PRIMARY KEY (bot, label)
);
"""


@dataclass
class Trades:
    """Finished demo trades of one bot: close time, dollars after costs."""
    ts: list[float] = field(default_factory=list)
    usd: list[float] = field(default_factory=list)
    source: str = ""

    @property
    def n(self) -> int:
        return len(self.usd)

    @property
    def total(self) -> float:
        return float(sum(self.usd))

    @property
    def win_rate(self) -> float | None:
        return sum(u > 0 for u in self.usd) / self.n if self.n else None

    @property
    def worst_drop(self) -> float:
        peak = equity = drop = 0.0
        for u in self.usd:
            equity += u
            peak = max(peak, equity)
            drop = max(drop, peak - equity)
        return drop


@dataclass
class Test:
    label: str
    trades: int | None
    usd: float
    win_rate: float | None = None
    ts: float | None = None

    @property
    def passes(self) -> bool:
        return (self.trades or 0) >= RULES["test_min_trades"] and self.usd > 0


@dataclass
class Bot:
    key: str
    name: str
    last_seen: float | None
    tests: list[Test]
    trades: Trades
    step: int = 1                 # highest step passed (1-5)
    tested_lost: bool = False     # a past test exists and none passed
    alive: bool = False
    drift: str = ""               # "" or a warning
    why_not: str = ""             # what stops it reaching the next step


# ---------------------------------------------------------------------------
# Reading the bots' databases (read-only; a missing file or table means "nothing yet")
# ---------------------------------------------------------------------------
def _ro(path: str) -> sqlite3.Connection | None:
    if not path or not Path(path).is_file():
        return None
    return sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True, timeout=10)


def _q(conn: sqlite3.Connection | None, sql: str, args: tuple = ()) -> list:
    if conn is None:
        return []
    try:
        return conn.execute(sql, args).fetchall()
    except sqlite3.OperationalError:
        return []


def paths(env: dict | None = None) -> dict[str, str]:
    env = os.environ if env is None else env
    # "or": a key left empty in .env (GOLD_DB_PATH=) means the default, not "" (which would be the current folder)
    return {"gold": env.get("GOLD_DB_PATH") or str(HERE / "gold.db"),
            "pairs": env.get("PAIRS_DB_PATH") or str(HERE / "pairs_bot.db"),
            "progress": env.get("PROGRESS_DB_PATH") or str(HERE / "progress.db")}


GOLD_APP_HEARTBEAT = HERE.parent / "gold-app" / "data" / "worker_heartbeat.txt"


def gold_app_seen(path: Path | str | None = None) -> float | None:
    """When the gold app's worker (gold-app/scripts/run_paper_worker.py) last finished a pass, as a Unix time."""
    path = path or os.environ.get("GOLD_APP_HEARTBEAT") or GOLD_APP_HEARTBEAT
    try:
        return datetime.fromisoformat(Path(path).read_text().strip()).timestamp()
    except (OSError, ValueError):
        return None


def last_seen(dbs: dict[str, str]) -> dict[str, float | None]:
    g, p = _ro(dbs["gold"]), _ro(dbs["pairs"])
    try:
        one = lambda rows: rows[0][0] if rows and rows[0][0] is not None else None
        old = one(_q(g, "SELECT ts FROM gold_heartbeat WHERE id = 1"))      # the retired gold desk
        new = gold_app_seen()
        return {"gold": max((t for t in (old, new) if t is not None), default=None),
                "pairs": one(_q(p, "SELECT MAX(ts) FROM opportunities")),
                "longonly": one(_q(p, "SELECT MAX(ts) FROM long_decisions"))}
    finally:
        for c in (g, p):
            c and c.close()


def passing_gold_timeframes(g: sqlite3.Connection | None) -> list[str]:
    """Gold timeframes whose test on real past prices passed the step-2 rule, longest first (1D, 4h, ...)."""
    order = {"1D": 0, "4h": 1, "1h": 2, "15m": 3, "5m": 4}
    rows = _q(g, "SELECT DISTINCT tf FROM gold_validation WHERE source != 'sim' AND trades >= ? AND usd > 0",
              (RULES["test_min_trades"],))
    return sorted((r[0] for r in rows), key=lambda tf: order.get(tf, 9))


def demo_trades(dbs: dict[str, str]) -> dict[str, Trades]:
    """Gold: demo account trades (MetaTrader or OANDA) when there are any, else the advice followed on paper (its own track record).

    Once a gold timeframe has passed its past-prices test, only the passing timeframes count: a timeframe that lost
    money on past prices (5m, say) stays on the Gold desk page as information but can't drag the ladder down."""
    g, p = _ro(dbs["gold"]), _ro(dbs["pairs"])
    try:
        out = {}
        tfs = passing_gold_timeframes(g)
        only = f" AND tf IN ({','.join('?' * len(tfs))})" if tfs else ""
        rows = _q(g, f"SELECT closed_ts, profit FROM gold_trades WHERE status = 'closed'{only} ORDER BY closed_ts",
                  tuple(tfs))
        src = "demo account trades"
        if not rows:
            rows = _q(g, "SELECT closed_ts, usd FROM gold_advice WHERE result IN ('won','lost','expired') "
                         f"AND usd IS NOT NULL{only} ORDER BY closed_ts", tuple(tfs))
            src = "advice followed on paper"
        if tfs:
            src += f" ({', '.join(tfs)} only: the timeframes that passed)"
        out["gold"] = Trades([r[0] for r in rows], [float(r[1]) for r in rows], src)
        rows = _q(p, "SELECT closed_at, net_pnl FROM shadow_trades WHERE closed_at IS NOT NULL AND net_pnl IS NOT NULL "
                     "ORDER BY closed_at")
        out["pairs"] = Trades([r[0] for r in rows], [float(r[1]) for r in rows], "demo shadow trades")
        rows = _q(p, "SELECT closed_at, net_pnl FROM long_trades WHERE closed_at IS NOT NULL AND net_pnl IS NOT NULL "
                     "AND strategy != 'hold' ORDER BY closed_at")
        out["longonly"] = Trades([r[0] for r in rows], [float(r[1]) for r in rows], "demo trades")
        return out
    finally:
        for c in (g, p):
            c and c.close()


def past_tests(dbs: dict[str, str]) -> dict[str, list[Test]]:
    out: dict[str, list[Test]] = {k: [] for k in NAMES}
    g = _ro(dbs["gold"])
    try:
        for tf, source, ts, trades, usd, wr in _q(g, "SELECT tf, source, ts, trades, usd, win_rate FROM gold_validation "
                                                    "WHERE source != 'sim' ORDER BY tf"):
            out["gold"].append(Test(f"{tf} candles, {source} prices", trades, usd, wr, ts))
    finally:
        g and g.close()
    for bot, day, label, trades, usd, wr in KNOWN_TESTS:
        out[bot].append(Test(label, trades, usd, wr, time.mktime(time.strptime(day, "%Y-%m-%d"))))
    c = _ro(dbs["progress"])
    try:
        for bot, ts, label, trades, usd, wr in _q(c, "SELECT bot, ts, label, trades, usd, win_rate FROM bot_tests"):
            out.setdefault(bot, []).append(Test(label, trades, usd, wr, ts))
    finally:
        c and c.close()
    return out


def record_test(path: str, bot: str, label: str, trades: int, usd: float, win_rate: float | None = None) -> None:
    conn = sqlite3.connect(path, timeout=10)
    try:
        conn.executescript(SCHEMA)
        conn.execute("INSERT OR REPLACE INTO bot_tests VALUES (?,?,?,?,?,?)",
                     (bot, time.time(), label, trades, usd, win_rate))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Judging: the ladder, the alive light, drift
# ---------------------------------------------------------------------------
def drift_of(tests: list[Test], live: Trades) -> str:
    """Compares live demo results with the best passing past test (or the latest one)."""
    if live.n < RULES["drift_min_trades"] or not tests:
        return ""
    ref = next((t for t in tests if t.passes), tests[-1])
    if ref.win_rate is not None and live.win_rate is not None and \
            live.win_rate * 100 < ref.win_rate * 100 - RULES["drift_win_points"]:
        return (f"Live wins {live.win_rate:.0%} of trades against {ref.win_rate:.0%} in the past test "
                f"({ref.label}). The pattern may have stopped working.")
    if ref.trades and ref.usd > 0 and live.total / live.n < 0:
        return (f"The past test made ${ref.usd / ref.trades:+,.0f} a trade but live is losing "
                f"${-live.total / live.n:,.0f} a trade.")
    return ""


def judge(key: str, seen: float | None, tests: list[Test], live: Trades, now: float | None = None) -> Bot:
    now = now or time.time()
    b = Bot(key, NAMES[key], seen, tests, live)
    b.alive = seen is not None and now - seen <= QUIET_MINUTES[key] * 60
    b.drift = drift_of(tests, live)
    if not any(t.passes for t in tests):
        b.tested_lost = bool(tests)
        b.why_not = ("No past test has made money with enough trades yet." if tests
                     else "Not tested on past prices yet.")
        return b
    b.step = 2
    if not (b.alive and live.n >= RULES["live_min_trades"]):
        b.why_not = (f"Not running right now." if not b.alive else
                     f"{live.n} of {RULES['live_min_trades']} finished demo trades so far.")
        return b
    b.step = 3
    days = (now - live.ts[0]) / 86400 if live.ts else 0
    misses = []
    if days < RULES["proven_days"]:
        misses.append(f"{days:.0f} of {RULES['proven_days']} days")
    if live.n < RULES["proven_min_trades"]:
        misses.append(f"{live.n} of {RULES['proven_min_trades']} trades")
    if live.total <= 0:
        misses.append(f"demo result ${live.total:+,.0f}")
    if live.worst_drop >= RULES["max_drop_usd"]:
        misses.append(f"worst drop ${live.worst_drop:,.0f}")
    if b.drift:
        misses.append("drifting from the past test")
    if misses:
        b.why_not = "Still needs: " + ", ".join(misses) + "."
        return b
    b.step = 4
    b.why_not = "Passed every demo rule. Real money is your decision, and should start small."
    return b


def board(env: dict | None = None, now: float | None = None) -> list[Bot]:
    dbs = paths(env)
    seen, live, tests = last_seen(dbs), demo_trades(dbs), past_tests(dbs)
    return [judge(k, seen[k], tests[k], live[k], now) for k in NAMES]


# ---------------------------------------------------------------------------
# One money view, and the change log with results
# ---------------------------------------------------------------------------
def money(bots: list[Bot], now: float | None = None) -> dict:
    now = now or time.time()
    day = time.mktime(time.localtime(now)[:3] + (0, 0, 0, 0, 0, -1))
    rows = sorted((t, u, b.key) for b in bots for t, u in zip(b.trades.ts, b.trades.usd) if t is not None)
    allt = Trades([r[0] for r in rows], [r[1] for r in rows])
    return {"total": allt.total, "today": sum(u for t, u, _ in rows if t >= day), "trades": allt.n,
            "worst_drop": allt.worst_drop, "win_rate": allt.win_rate,
            "curve": [(t, sum(u for _, u, _ in rows[:i + 1])) for i, (t, _, _) in enumerate(rows)],
            "by_bot": {b.key: b.trades.total for b in bots}}


def merges(repo: Path = HERE, limit: int = 15) -> list[tuple[float, str]]:
    """Merged pull requests on this branch, newest first: (time, title). Empty when git isn't available."""
    try:
        out = subprocess.run(["git", "-C", str(repo), "log", "--first-parent", "--merges", f"-{limit}",
                              "--format=%ct%x1f%s%x1f%b%x1e"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for rec in filter(str.strip, out.split("\x1e")):
        ts, subject, body = (rec.strip().split("\x1f") + ["", ""])[:3]
        title = next((ln.strip() for ln in body.splitlines() if ln.strip()), subject)
        found.append((float(ts), title))
    return found


def change_log(changes: list[tuple[float, str]], bots: list[Bot], days: int = 7, min_trades: int = 5) -> list[dict]:
    """Each change with all bots' demo dollars in the week before and the week after it."""
    rows = [(t, u) for b in bots for t, u in zip(b.trades.ts, b.trades.usd) if t is not None]
    span = days * 86400
    out = []
    for ts, title in changes:
        before = [u for t, u in rows if ts - span <= t < ts]
        after = [u for t, u in rows if ts <= t < ts + span]
        if len(before) < min_trades or len(after) < min_trades:
            verdict = "Not enough demo trades around it to tell"
        else:
            verdict = "Helped" if sum(after) > sum(before) else "Didn't help"
        out.append({"ts": ts, "title": title, "before": sum(before), "after": sum(after),
                    "n_before": len(before), "n_after": len(after), "verdict": verdict})
    return out


def ping(url: str) -> bool:
    """Tells an outside watchdog (e.g. healthchecks.io) that everything is running. When the pings stop, because
    the laptop slept or crashed, the watchdog alerts your phone: the one alert the laptop can't send itself."""
    if not url.startswith("https://"):
        return False
    import urllib.request
    try:
        urllib.request.urlopen(url, timeout=10).read()
        return True
    except OSError:
        return False


def text(bots: list[Bot], m: dict) -> str:
    lines = []
    for b in bots:
        light = "ON " if b.alive else "OFF"
        lines.append(f"[{light}] {b.name:<10} step {b.step} of 5 ({STEPS[b.step - 1]}). {b.why_not}")
        if b.drift:
            lines.append(f"      Drift: {b.drift}")
    lines.append(f"All bots, demo: ${m['total']:+,.0f} over {m['trades']} trades, today ${m['today']:+,.0f}, "
                 f"worst drop ${m['worst_drop']:,.0f}.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Where each bot stands, from built to real money")
    ap.add_argument("--record-test", nargs=2, metavar=("BOT", "LABEL"), help=f"save a past-prices result ({', '.join(NAMES)})")
    ap.add_argument("--trades", type=int)
    ap.add_argument("--usd", type=float)
    ap.add_argument("--win-rate", type=float, help="0-1")
    args = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(HERE / ".env")
    except ImportError:
        pass
    if args.record_test:
        bot, label = args.record_test
        if bot not in NAMES or args.trades is None or args.usd is None:
            ap.error(f"needs a bot ({', '.join(NAMES)}), --trades and --usd")
        record_test(paths()["progress"], bot, label, args.trades, args.usd, args.win_rate)
        print(f"Saved: {NAMES[bot]}, {label}, {args.trades} trades, ${args.usd:+,.0f}.")
        return
    bots = board()
    print(text(bots, money(bots)))


if __name__ == "__main__":
    main()
