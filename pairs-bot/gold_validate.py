"""Gold validation: replays the gold desk's advice over past gold candles and checks whether the score means anything.

    python gold_validate.py                          # MetaTrader 5 if GOLD_SOURCE=mt5, else OANDA, else simulated
    python gold_validate.py --source mt5 --timeframes 15m,1h,4h
    python gold_validate.py --source sim             # offline try-out on simulated prices

At every past candle it uses only what was known then: the same signals, the same score (half signal strength, half
how often the same setup worked in the last 2,000 candles, counting only trades that had already finished), the same
stop and target, the same one-trade-per-timeframe rule and the same pause after 4 losses in a row. Costs are taken
off every trade. It does not know past news or calendar events, so it can't test the stand-aside rule.

Then it answers, per timeframe: do BUY/SELL calls make money after costs, does a 75+ score win more often than a
60-74 score, and did it work in both halves of the period. Results are saved to gold.db for the Gold desk page.
Past results don't promise future ones. Not financial advice.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import gold as g

HERE = Path(__file__).resolve().parent
DEFAULT_BARS = {"5m": 60_000, "15m": 40_000, "1h": 30_000, "4h": 9_000, "1D": 3_000}   # ~6 months of 5m ... ~10 years daily
MIN_TRADES = 30

SCHEMA = """
CREATE TABLE IF NOT EXISTS gold_validation (
    tf TEXT, source TEXT, ts REAL, start REAL, end REAL, candles INTEGER, trades INTEGER, win_rate REAL,
    avg_r REAL, usd REAL, max_dd_usd REAL, first_half_usd REAL, second_half_usd REAL,
    bands TEXT, verdict TEXT, reason TEXT, PRIMARY KEY (tf, source)
);
"""


def setups(df: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    """For every closed candle: signal strength, side, stop/target, and how a trade from its close ended (after costs)."""
    ind = g.indicators(df)
    n = len(ind)
    rows = []
    for i in range(200, n - 1):
        row = ind.iloc[i]
        s, _ = g.strength(row)
        side = 1 if s > 0 else -1
        entry, atr = float(row["close"]), float(row["atr"])
        if not atr or np.isnan(atr):
            continue
        stop, target = entry - side * g.STOP_ATR * atr, entry + side * g.TARGET_ATR * atr
        res, r, bars = g.outcome(ind, i, side, entry, stop, target)
        cost_r = 2 * cost_bps / 1e4 * entry / (g.STOP_ATR * atr)
        cost_share = 2 * cost_bps / 1e4 * entry / (g.TARGET_ATR * atr)
        rows.append((i, s, side, res, r - cost_r, i + bars if res != "open" else n + 10, cost_share))
    return pd.DataFrame(rows, columns=["i", "s", "side", "result", "r", "known_at", "cost_share"])


def replay(df: pd.DataFrame, tf: str, cost_bps: float, window: int = g.BARS) -> pd.DataFrame:
    """Walks forward candle by candle and returns the trades the desk would have taken, with their score and result."""
    t = setups(df, cost_bps)
    if t.empty:
        return pd.DataFrame(columns=["i", "time", "side", "score", "result", "r"])
    i_arr, s_arr, side_arr = t["i"].to_numpy(), t["s"].to_numpy(), t["side"].to_numpy()
    r_arr, known = t["r"].to_numpy(), t["known_at"].to_numpy()
    strong = np.abs(s_arr) >= 0.2                         # the live track record only counts setups this strong
    trades, busy_until = [], -1
    losses, paused_at = 0, None
    for k in range(len(t)):
        i = i_arr[k]
        if i < 200 + g.MIN_CASES or i <= busy_until:
            continue
        s, side = s_arr[k], side_arr[k]
        lo = i - window
        mask = strong & (known <= i) & (i_arr >= lo) & (i_arr < i) & (side_arr == side) & (np.abs(np.abs(s_arr) - abs(s)) <= 0.15)
        cases = int(mask.sum())
        wr = float((r_arr[mask] > 0).mean()) if cases >= g.MIN_CASES else 0.5
        score = g.score_of(s, wr, cases, float(t["cost_share"].iat[k]))
        if paused_at is not None:                         # 4 losses in a row: watch, resume on a 70+ after 6 candles
            if i - paused_at >= g.COOLDOWN_BARS and score >= g.RESUME_SCORE:
                paused_at, losses = None, 0
            else:
                continue
        if g.action_of(s, score) == "WAIT" or t["result"].iat[k] == "open":
            continue
        r = float(r_arr[k])
        trades.append((i, df.index[i], "BUY" if side > 0 else "SELL", score, t["result"].iat[k], r))
        busy_until = int(known[k])                        # one trade per timeframe at a time
        losses = losses + 1 if r <= 0 else 0
        if losses >= g.LOSS_STREAK:
            paused_at = busy_until
    return pd.DataFrame(trades, columns=["i", "time", "side", "score", "result", "r"])


def summarize(trades: pd.DataFrame, df: pd.DataFrame, tf: str, source: str) -> dict:
    usd = trades["r"] * g.RISK_USD
    equity = usd.cumsum()
    mid = df.index[len(df) // 2]
    bands = {}
    for name, lo, hi in (("60-74", g.MIN_SCORE, g.HIGH_SCORE - 1), ("75+", g.HIGH_SCORE, 100)):
        b = trades[(trades["score"] >= lo) & (trades["score"] <= hi)]
        bands[name] = {"trades": int(len(b)), "win_rate": float((b["r"] > 0).mean()) if len(b) else None,
                       "avg_r": float(b["r"].mean()) if len(b) else None, "usd": float(b["r"].sum() * g.RISK_USD)}
    first = float(usd[trades["time"] < mid].sum()) if len(trades) else 0.0
    second = float(usd[trades["time"] >= mid].sum()) if len(trades) else 0.0
    out = {"tf": tf, "source": source, "ts": time.time(), "start": df.index[0].timestamp(), "end": df.index[-1].timestamp(),
           "candles": len(df), "trades": int(len(trades)),
           "win_rate": float((trades["r"] > 0).mean()) if len(trades) else 0.0,
           "avg_r": float(trades["r"].mean()) if len(trades) else 0.0, "usd": float(usd.sum()),
           "max_dd_usd": float((equity.cummax().clip(lower=0) - equity).max()) if len(trades) else 0.0,
           "first_half_usd": first, "second_half_usd": second, "bands": bands}
    out["verdict"], out["reason"] = verdict(out)
    return out


def verdict(v: dict) -> tuple[str, str]:
    if v["trades"] < MIN_TRADES:
        return "TOO FEW", f"only {v['trades']} trades; needs {MIN_TRADES}+ to judge"
    if v["usd"] <= 0:
        return "LOSES", f"{v['trades']} trades lost ${-v['usd']:,.0f} after costs"
    if v["first_half_usd"] <= 0 or v["second_half_usd"] <= 0:
        return "MIXED", "made money overall but lost in one half of the period"
    hi, mid = v["bands"]["75+"], v["bands"]["60-74"]
    if hi["trades"] >= 10 and mid["trades"] >= 10 and hi["avg_r"] is not None and hi["avg_r"] < mid["avg_r"]:
        return "PASSES*", "made money in both halves, but 75+ scores did no better than 60-74"
    return "PASSES", "made money after costs in both halves of the period"


def save(conn, v: dict) -> None:
    conn.executescript(SCHEMA)
    row = dict(v, bands=json.dumps(v["bands"]))
    cols = list(row)
    conn.execute(f"INSERT OR REPLACE INTO gold_validation ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                 tuple(row.values()))


def report(v: dict) -> str:
    days = (v["end"] - v["start"]) / 86400
    b = v["bands"]
    fmt = lambda x: "-" if x["win_rate"] is None else f"{x['trades']} trades, {x['win_rate']:.0%} won, {x['avg_r']:+.2f}R, ${x['usd']:+,.0f}"
    return (f"{v['tf']:>4}  {v['verdict']:<8} {v['trades']:>4} trades over {days:,.0f} days, {v['win_rate']:.0%} won, "
            f"${v['usd']:+,.0f} (worst drop ${v['max_dd_usd']:,.0f}); halves ${v['first_half_usd']:+,.0f} / "
            f"${v['second_half_usd']:+,.0f}\n      60-74: {fmt(b['60-74'])}\n      75+:   {fmt(b['75+'])}\n      {v['reason']}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Replay the gold desk's advice over past gold candles, after costs")
    ap.add_argument("--source", choices=("auto", "mt5", "oanda", "sim"), default="auto")
    ap.add_argument("--timeframes", default="5m,15m,1h,4h,1D")
    ap.add_argument("--bars", type=int, help="candles per timeframe (default: about 6 months of 5m up to 10 years daily)")
    ap.add_argument("--db")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    try:
        from dotenv import load_dotenv
        load_dotenv(HERE / ".env")
    except ImportError:
        pass
    env = dict(os.environ)
    if args.source != "auto":
        env["GOLD_SOURCE"] = args.source
    source = g.SimGold() if env.get("GOLD_SOURCE") == "sim" else g.source_from_env(env)
    conn = g.connect(args.db or os.environ.get("GOLD_DB_PATH") or str(HERE / "gold.db"))
    cost = g.SPREAD_BPS.get(source.name, 2.0)
    print(f"Gold validation on {source.name} prices, costs {cost} bps a side, ${g.RISK_USD:,.0f} risk a trade (demo).")
    for tf in [t.strip() for t in args.timeframes.split(",") if t.strip() in g.TIMEFRAMES]:
        want = args.bars or DEFAULT_BARS[tf]
        if source.name == "oanda":
            want = min(want, 5000)                       # OANDA's limit per request
        try:
            df = source.candles(tf, want)
        except Exception as exc:
            print(f"{tf:>4}  no prices: {exc}")
            continue
        if len(df) < 400:
            print(f"{tf:>4}  only {len(df)} candles: not enough")
            continue
        v = summarize(replay(df, tf, cost), df, tf, source.name)
        save(conn, v)
        conn.commit()
        print(report(v))
    print("Saved to gold.db: see the 'Tested on past gold' tab on the Gold desk page. Past results don't promise future ones.")


if __name__ == "__main__":
    main()
