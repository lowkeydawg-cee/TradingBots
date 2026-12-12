"""Research runs on other markets (config/markets.yaml): the gold experiment's exact design, applied to another
market's five-minute candles with that market's own costs and trading hours. Nothing here trades, and the app itself
stays gold-only. Candles are kept in data/markets/<KEY>-<BASE>.csv.gz, separate from the gold database.

A market's `base` (markets.yaml, default M5) is the candle size downloaded and stored. Twelve Data's free plan
cannot afford 5-minute history for many markets while the live gold app also uses the key (about 170 requests per
market against roughly 150 a day left over), so markets tested only on M30/H1 store 30-minute candles instead:
same prices, about a tenth of the requests. The experiment then aggregates from that base under the same rules.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import yaml

from app.backtesting import experiment
from app.domain.enums import Granularity
from app.market_data import quality_service
from app.risk.limits import Instrument, RiskLimits
from app.risk.news_blackout import NewsBlackout
from app.settings import ROOT

CONFIG = ROOT / "config" / "markets.yaml"
DATA_DIR = ROOT / "data" / "markets"
BINANCE_KLINES = "https://data-api.binance.vision/api/v3/klines"   # public market data, no key
COLS = ["open", "high", "low", "close", "volume"]


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text()))


def market(key: str, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    ms = (cfg or load_config())["markets"]
    if key not in ms:
        raise KeyError(f"unknown market {key!r}; configured: {', '.join(ms)}")
    return {"key": key, **ms[key]}


def base_of(key: str, cfg: dict[str, Any] | None = None) -> Granularity:
    try:
        return Granularity(market(key, cfg).get("base", "M5"))
    except (KeyError, FileNotFoundError):
        return Granularity.M5


def data_path(key: str, folder: Path = DATA_DIR, base_g: Granularity | None = None) -> Path:
    return folder / f"{key}-{(base_g or base_of(key)).value}.csv.gz"


def load_candles(key: str, folder: Path = DATA_DIR, base_g: Granularity | None = None) -> pd.DataFrame:
    p = data_path(key, folder, base_g)
    if not p.exists():
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz="UTC"))
    df = pd.read_csv(p, index_col=0)
    if df.empty:
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz="UTC"))
    df.index = pd.to_datetime(df.index, utc=True)
    return df[COLS].astype(float)


def save_candles(key: str, df: pd.DataFrame, folder: Path = DATA_DIR, base_g: Granularity | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = data_path(key, folder, base_g)
    if df.empty:                        # nothing downloaded (e.g. every month refused): leave the store as it is
        return p
    old = load_candles(key, folder, base_g)
    both = pd.concat([old, df[COLS]]) if len(old) else df[COLS]
    both = both[~both.index.duplicated(keep="last")].sort_index()
    both.to_csv(p, compression="gzip")
    return p


# --- downloads ---------------------------------------------------------------------------------------------------
def parse_binance(rows: list[list[Any]]) -> pd.DataFrame:
    """Binance kline rows -> candles indexed by OPEN time (UTC), like every other candle in this app."""
    if not rows:
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz="UTC"))
    idx = pd.to_datetime([int(r[0]) for r in rows], unit="ms", utc=True)
    return pd.DataFrame({k: [float(r[i]) for r in rows] for i, k in enumerate(COLS, start=1)}, index=idx)


def fetch_binance(symbol: str, start: datetime, end: datetime, client: httpx.Client | None = None,
                  pause: float = 0.25, log: Callable[[str], None] = print) -> pd.DataFrame:
    """Every closed five-minute kline from start to end, 1000 per request, oldest first."""
    own = client is None
    cl = client or httpx.Client(timeout=30)
    frames, t = [], int(start.timestamp() * 1000)
    stop = int(end.timestamp() * 1000)
    try:
        while t < stop:
            for attempt in range(5):
                try:
                    resp = cl.get(BINANCE_KLINES, params={"symbol": symbol, "interval": "5m", "startTime": t,
                                                          "endTime": stop, "limit": 1000})
                    resp.raise_for_status()
                    rows = resp.json()
                    break
                except httpx.HTTPError as exc:
                    if attempt == 4:
                        raise
                    log(f"retry after {type(exc).__name__}")
                    time.sleep(5 * (attempt + 1))
            if not rows:
                break
            df = parse_binance(rows)
            frames.append(df)
            t = int(rows[-1][0]) + 5 * 60 * 1000
            if len(frames) % 50 == 0:
                log(f"{symbol}: up to {df.index[-1]}")
            time.sleep(pause)
    finally:
        if own:
            cl.close()
    if not frames:
        return parse_binance([])
    out = pd.concat(frames)
    now = pd.Timestamp(datetime.now(UTC))
    out = out[out.index + pd.Timedelta(minutes=5) <= now]          # closed candles only
    return out[~out.index.duplicated(keep="last")].sort_index()


def month_coverage(df: pd.DataFrame, month_start: datetime, month_end: datetime,
                   base_g: Granularity = Granularity.M5) -> float:
    """Share of the period's base-candle slots (weekdays only, roughly) already stored."""
    if df.empty:
        return 0.0
    n = int(((df.index >= pd.Timestamp(month_start)) & (df.index < pd.Timestamp(month_end))).sum())
    days = max(1, int(np.busday_count(month_start.date(), month_end.date())))
    return n / (days * 86400 // base_g.seconds)


def _months_per_chunk(base_g: Granularity) -> int:
    """Calendar months that fit in one 5000-candle request, at about 23 trading days a month (M5: 1, M30: 4, H1: 9).
    A chunk that overshoots is still complete: history() pages on, it just costs one more request."""
    return max(1, int(5000 // (23 * 86400 // base_g.seconds)))


def fetch_twelvedata(symbol: str, api_key: str, start: datetime, end: datetime,
                     log: Callable[[str], None] = print, have: pd.DataFrame | None = None,
                     min_coverage: float = 0.6,
                     base_g: Granularity = Granularity.M5) -> tuple[pd.DataFrame, list[str]]:
    """Chunk by chunk (one month for M5, several for coarser bases, so each chunk is about one request and one
    failed chunk does not lose the rest); chunks already stored with at least `min_coverage` of their candles are
    skipped, so a rerun fills only the holes. Stops at the daily request limit (later chunks are reported as not
    fetched). Returns the candles and the failed chunks."""
    from app.market_data.twelvedata_adapter import TwelveDataGold
    src = TwelveDataGold(api_key, 0.0, symbol=symbol)
    frames, failed = [], []
    t = start
    try:
        while t < end:
            nxt = t
            for _ in range(_months_per_chunk(base_g)):
                nxt = (nxt.replace(day=1) + timedelta(days=32)).replace(day=1)
            nxt = min(nxt, end)
            if have is not None and nxt < end and month_coverage(have, t, nxt, base_g) >= min_coverage:
                t = nxt
                continue
            try:
                frames.append(src.history(base_g, t, nxt))
                log(f"{symbol}: {t:%Y-%m} ok")
            except Exception as exc:  # recorded, never silently skipped
                failed.append(f"{t:%Y-%m}: {type(exc).__name__}: {str(exc)[:80]}")
                log(f"{symbol}: {t:%Y-%m} FAILED ({type(exc).__name__})")
                if "a day" in str(exc):
                    failed.append(f"stopped at {t:%Y-%m}: daily request limit; rerun the import later")
                    break
            t = nxt
    finally:
        src.close()
    out = pd.concat(frames) if frames else parse_binance([])
    return out[~out.index.duplicated(keep="last")].sort_index(), failed


# --- the run -----------------------------------------------------------------------------------------------------
def experiment_config(m: dict[str, Any], base: dict[str, Any] | None = None) -> dict[str, Any]:
    """The gold experiment's config with only this market's costs (and, for crypto, no session spread widening)."""
    cfg = dict(base or experiment.load_config())
    fin_bp = float((cfg.get("costs") or {}).get("financing_bp_per_day", 0.0))
    cfg["costs"] = {"spread_usd": 1.0, "slippage_usd": 0.0, "commission_usd": 0.0, "financing_usd_per_day": 0.0,
                    "spread_bp": float(m["spread_bp"]), **({"financing_bp_per_day": fin_bp} if fin_bp else {})}
    if not m.get("spread_widening", True):
        cfg["spread_widening"] = None
    cfg["waterfall"] = False
    return cfg


def limits_for(m: dict[str, Any], base: RiskLimits) -> RiskLimits:
    return base.model_copy(update={**(m.get("limits") or {}), "max_spread_usd": 1e9})


def instrument_for(m: dict[str, Any], base: Instrument) -> Instrument:
    return base.model_copy(update={"name": m["name"], "assumed_spread_usd": 0.0, **(m.get("instrument") or {})})


def run(key: str, limits: RiskLimits, instrument: Instrument, blackout: NewsBlackout | None,
        folder: Path = DATA_DIR, base_cfg: dict[str, Any] | None = None, check_lookahead: bool = True,
        progress: Callable[[str], None] | None = None, folder_out: Path | None = None,
        base_override: Granularity | None = None) -> dict[str, Any]:
    m = market(key)
    base_g = base_override or Granularity(m.get("base", "M5"))
    m5 = load_candles(key, folder, base_g)
    if len(m5) < 200:
        raise ValueError(f"{key}: only {len(m5)} {base_g.value} candles stored; run the import first")
    cfg = experiment_config(m, base_cfg)
    cfg["base_timeframe"] = base_g.value
    fin_bp = cfg["costs"].pop("financing_bp_per_day", 0.0)
    if fin_bp:   # holding cost per unit per day, from basis points of the typical (median) price of this dataset
        cfg["costs"]["financing_usd_per_day"] = float(m5["close"].median()) * fin_bp / 1e4
    with quality_service.calendar(m["calendar"]):
        m5 = m5[quality_service.in_trading_hours(pd.DatetimeIndex(m5.index), base_g.seconds)]
        rep = experiment.run(m5, limits_for(m, limits), instrument_for(m, instrument), blackout,
                             f"{m['name']} ({m['source']})", cfg=cfg, check_lookahead=check_lookahead,
                             folder=folder_out or ROOT / "data" / "experiment" / "markets" / key, progress=progress)
    rep["market"] = {"key": key, "name": m["name"], "source": m["source"], "calendar": m["calendar"],
                     "costs_round_trip_bp": m["spread_bp"], "base_timeframe": base_g.value,
                     "financing_bp_per_day": fin_bp or 0.0,
                     "note": "Research only: the app trades and advises on gold alone."}
    return rep
