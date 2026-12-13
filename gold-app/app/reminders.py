"""Taken / Skipped buttons on entry reminders (idea 4 of the 2026-12-13 review).

Each entry reminder carries two ntfy buttons. A tap makes the phone post "taken <id>" or "skipped <id>" to a second
ntfy topic (the alert topic plus "-replies"); the phone can always reach ntfy, even when the laptop is not reachable
from outside. The worker reads that topic every pass and writes each first answer once. The point is to measure the
gap between the rule's record and what is really done: how many reminders are acted on, and how late.

Both topics are secrets (anyone who knows them can read or post), so neither is ever logged or shown.
Nothing here places, changes or approves a trade.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app.logging_config import get_logger
from app.settings import ROOT

log = get_logger("reminders")
FOLDER = ROOT / "data" / "reminders"
ANSWERS = ("taken", "skipped")


def reminder_id(key: str) -> str:
    """Short stable id for a reminder (the dedupe key holds characters a button body should not)."""
    return hashlib.blake2s(key.encode(), digest_size=5).hexdigest()


def reply_url(notifier: Any) -> str:
    return f"{notifier.server}/{notifier.topic}-replies"


def actions(notifier: Any, rid: str) -> str:
    """ntfy 'Actions' header: two buttons that post the answer to the reply topic. Empty when alerts are off."""
    if not notifier.enabled:
        return ""
    url = reply_url(notifier)
    return "; ".join(f"http, {a.capitalize()}, {url}, method=POST, body={a} {rid}, clear=true" for a in ANSWERS)


def _read(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except OSError:
        return []


def _append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def record_sent(rid: str, info: dict[str, Any], now: datetime, folder: Path = FOLDER) -> None:
    _append(folder / "sent.jsonl", {"id": rid, "sent_at": now.isoformat(), **info})


def parse(lines: str) -> list[tuple[str, str, datetime, str]]:
    """(reminder id, answer, time, ntfy message id) for every well-formed answer in an ntfy JSON stream."""
    out = []
    for line in lines.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("event") != "message":
            continue
        parts = str(m.get("message", "")).strip().lower().split()
        if len(parts) == 2 and parts[0] in ANSWERS:
            out.append((parts[1], parts[0], datetime.fromtimestamp(int(m["time"]), UTC), str(m.get("id", ""))))
    return out


def run_once(c: Any, now: datetime | None = None, folder: Path = FOLDER,
             client: httpx.Client | None = None) -> dict[str, Any]:
    """Reads new answers from the reply topic; the first answer to each sent reminder is written once."""
    now = now or datetime.now(UTC)
    n = c.notifier
    if not n.enabled:
        return {"answers": 0, "note": "phone alerts are off"}
    state_path = folder / "poll.json"
    try:
        since = str(json.loads(state_path.read_text())["since"])
    except (OSError, ValueError, KeyError):
        since = "24h"
    try:
        http = client or httpx.Client(timeout=15)
        r = http.get(f"{reply_url(n)}/json", params={"poll": "1", "since": since})
        r.raise_for_status()
        text = r.text
    except Exception as exc:  # the next pass tries again
        log.warning("reply_poll_failed", error=type(exc).__name__)
        return {"answers": 0, "note": "could not read replies"}
    sent = {s["id"]: s for s in _read(folder / "sent.jsonl")}
    answered = {a["id"] for a in _read(folder / "answers.jsonl")}
    new, last = 0, None
    for rid, answer, at, mid in parse(text):
        last = mid or last
        if rid not in sent or rid in answered:
            continue                                        # unknown id, or already answered (first tap counts)
        answered.add(rid)
        s = sent[rid]
        minutes = round((at - datetime.fromisoformat(s["candle_closed_at"])).total_seconds() / 60, 1)
        _append(folder / "answers.jsonl", {"id": rid, "answer": answer, "at": at.isoformat(),
                                           "minutes_after_candle": minutes,
                                           **{k: s.get(k) for k in ("strategy", "timeframe", "side")}})
        new += 1
    if last:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps({"since": last}))
    return {"answers": new}


def summary(folder: Path = FOLDER) -> dict[str, Any]:
    """Per strategy and timeframe: reminders sent, taken, skipped, unanswered, and how late the taken ones were."""
    sent = _read(folder / "sent.jsonl")
    ans = {a["id"]: a for a in _read(folder / "answers.jsonl")}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for s in sent:
        groups.setdefault((s.get("strategy", "?"), s.get("timeframe", "?")), []).append(s)
    rows = []
    for (sid, tf), items in sorted(groups.items()):
        a = [ans[s["id"]] for s in items if s["id"] in ans]
        taken = [x for x in a if x["answer"] == "taken"]
        late = [float(x["minutes_after_candle"]) for x in taken]
        rows.append({"strategy": sid, "timeframe": tf, "reminders": len(items), "taken": len(taken),
                     "skipped": sum(x["answer"] == "skipped" for x in a), "no_answer": len(items) - len(a),
                     "median_minutes_late": round(float(np.median(late)), 1) if late else None})
    return {"rows": rows, "recent": [{**s, "answer": (ans.get(s["id"]) or {}).get("answer")} for s in sent[-10:]],
            "note": "Taken/Skipped come from the buttons on each reminder. Minutes late = from the signal candle's "
                    "close to the tap. Demo only; nothing here places a trade."}
