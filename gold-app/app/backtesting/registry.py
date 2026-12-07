"""Experiment registry and the holdout lock.

Every experiment run appends one line to data/experiment/registry.jsonl: run id, time, code commit, dataset hash,
design hash (strategies with versions and parameters, timeframes, costs, splits, gate), data source, periods, cost
scenarios, seeds and the number of variants tried. The record is append-only; nothing rewrites it.

Holdout lock: the last part of the data (the holdout) stays SEALED (not computed, not shown) until the design is
frozen and config/experiment.yaml says `holdout: {sealed: false}`. The first unsealed run writes
data/experiment/holdout_lock.json with the design hash and the holdout start. A later run that looks at an
overlapping holdout with a DIFFERENT design is marked "reused after a design change", and its results can no longer
reach PROVISIONAL LEADER: that holdout has effectively been used for tuning.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.settings import ROOT

OUT_DIR = ROOT / "data" / "experiment"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def dataset_hash(df: pd.DataFrame) -> str:
    cols = [c for c in ("open", "high", "low", "close") if c in df.columns]
    idx = pd.DatetimeIndex(df.index).asi8.astype(np.int64).tobytes()
    vals = np.ascontiguousarray(df[cols].to_numpy(dtype=float)).tobytes()
    return _sha(idx + vals)[:16]


def design_hash(design: dict[str, Any]) -> str:
    return _sha(json.dumps(design, sort_keys=True, default=str).encode())[:16]


def code_commit() -> str:
    env = os.environ.get("GOLD_APP_COMMIT")
    if env:
        return env[:40]
    git = shutil.which("git")
    if not git:
        return "unknown"
    try:
        out = subprocess.run([git, "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5,  # noqa: S603
                             check=False)
        dirty = subprocess.run([git, "status", "--porcelain", "--untracked-files=no", "--", "app", "config"],  # noqa: S603
                               cwd=ROOT, capture_output=True, text=True, timeout=5, check=False)
        sha = out.stdout.strip()[:12]
        return (sha + ("-modified" if dirty.stdout.strip() else "")) if sha else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def holdout_status(design: str, holdout_from: str, folder: Path | None = None, record: bool = True) -> str:
    """'fresh' when this design is the one that first unsealed this holdout; otherwise 'reused after a design
    change'. Only called for unsealed runs."""
    p = (folder or OUT_DIR) / "holdout_lock.json"
    try:
        lock = json.loads(p.read_text())
    except (OSError, ValueError):
        lock = None
    if lock is None:
        if record:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"design_hash": design, "holdout_from": holdout_from,
                                     "first_unsealed": datetime.now(UTC).isoformat()}, indent=1))
        return "fresh"
    # the holdout is always the newest part of the data, so a later holdout overlaps the locked one
    return "fresh" if lock.get("design_hash") == design else "reused after a design change"


def record(entry: dict[str, Any], folder: Path | None = None) -> None:
    folder = folder or OUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "registry.jsonl").open("a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def history(folder: Path | None = None, n: int = 30) -> list[dict[str, Any]]:
    p = (folder or OUT_DIR) / "registry.jsonl"
    if not p.is_file():
        return []
    rows = []
    for line in p.read_text().splitlines()[-n:]:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return list(reversed(rows))
