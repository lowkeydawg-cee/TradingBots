"""Provenance manifest for every imported historical dataset (data/manifests/).

A manifest records where candles came from and what is known to be wrong with them, so a backtest result can always
be traced to its exact data: provider, symbol, timezone and timestamp convention, whether bid/ask exist, how bars
were built, the session convention, missing and duplicate intervals, invalid bars, revisions, download time, a
content hash, terms note, date range and granularity. If a source gives one price (no bid/ask), the manifest says
so and backtests must apply a labelled spread model.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.domain.enums import Granularity
from app.market_data.quality_service import market_open
from app.settings import ROOT

OUT_DIR = ROOT / "data" / "manifests"
SESSION_CONVENTION = ("COMEX-style gold hours: Sunday 18:00 to Friday 17:00 New York time with a daily break "
                      "17:00-18:00; gaps outside those hours are expected and not counted as missing")


def content_hash(df: pd.DataFrame) -> str:
    cols = [c for c in ("open", "high", "low", "close") if c in df.columns]
    b = pd.DatetimeIndex(df.index).asi8.astype(np.int64).tobytes() + np.ascontiguousarray(
        df[cols].to_numpy(dtype=float)).tobytes()
    return hashlib.sha256(b).hexdigest()[:16]


def missing_intervals(df: pd.DataFrame, g: Granularity, limit: int = 200) -> tuple[int, list[list[str]]]:
    """Candles missing while the market was open, merged into [first, last] intervals."""
    if len(df) < 2 or g is Granularity.D:
        return 0, []
    idx = pd.DatetimeIndex(df.index)
    step = pd.Timedelta(seconds=g.seconds)
    full = pd.date_range(idx[0], idx[-1], freq=step)
    miss = [t for t in full.difference(idx) if market_open((t + step / 2).to_pydatetime())]
    spans: list[list[str]] = []
    for t in miss:
        if spans and pd.Timestamp(spans[-1][1]) + step == t:
            spans[-1][1] = str(t)
        else:
            spans.append([str(t), str(t)])
    return len(miss), spans[:limit]


def build(raw: pd.DataFrame, provider: str, symbol: str, g: Granularity, *, bid_ask: bool, construction: str,
          terms: str, limitations: str, downloaded_at: datetime | None = None) -> dict[str, Any]:
    idx = pd.DatetimeIndex(raw.index)
    o, h, lo, c = (raw[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    invalid = int(((h < np.maximum(o, c)) | (lo > np.minimum(o, c)) | (h < lo)).sum())
    clean = raw[~idx.duplicated(keep="last")].sort_index()
    n_missing, spans = missing_intervals(clean, g)
    expected = len(clean) + n_missing
    return {
        "provider": provider, "symbol": symbol, "granularity": g.value,
        "timezone": "UTC", "timestamp_convention": "candle OPEN time; a candle is used only after it closes",
        "bid_ask_available": bid_ask,
        "price_basis": "bid and ask" if bid_ask else "one price per bar (no bid/ask): a labelled spread model applies",
        "bar_construction": construction, "session_convention": SESSION_CONVENTION,
        "rows": int(len(clean)), "first": str(clean.index[0]) if len(clean) else None,
        "last": str(clean.index[-1]) if len(clean) else None,
        "duplicate_bars": int(idx.duplicated().sum()),
        "out_of_order_bars": int((np.diff(idx.asi8) < 0).sum()) if len(idx) > 1 else 0,
        "invalid_ohlc_bars": invalid, "missing_bars": n_missing, "missing_intervals": spans,
        "coverage": round(len(clean) / expected, 4) if expected else None,
        "revisions": "not published by the provider (unknown)",
        "downloaded_at": (downloaded_at or datetime.now(UTC)).isoformat(),
        "content_hash": content_hash(clean), "terms": terms, "limitations": limitations,
    }


def save(m: dict[str, Any], folder: Path | None = None) -> Path:
    folder = folder or OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(m, indent=1, default=str)
    m_hash = hashlib.sha256(text.encode()).hexdigest()[:16]
    m = {**m, "manifest_hash": m_hash}
    text = json.dumps(m, indent=1, default=str)
    path = folder / f"{m['provider']}-{m['granularity']}-{str(m['first'])[:10]}-{str(m['last'])[:10]}.json"
    path.write_text(text)
    (folder / f"latest-{m['provider']}-{m['granularity']}.json").write_text(text)
    return path


def latest(provider: str, g: Granularity = Granularity.M5, folder: Path | None = None) -> dict[str, Any] | None:
    p = (folder or OUT_DIR) / f"latest-{provider}-{g.value}.json"
    try:
        return dict(json.loads(p.read_text()))
    except (OSError, ValueError):
        return None
