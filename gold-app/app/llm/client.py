"""The only door to the language model (Claude). Deterministic code never waits on it.

- Allowed purposes only (Purpose): design reviews, rejection-report interpretation, unusual losses, weekly reports,
  data-quality incidents, strategy drift, comparing versions after evaluation. Never per candle or tick: each
  purpose has a minimum gap between calls and there is a daily cap (config/llm.yaml).
- If the model is unavailable (no key, no SDK, network error, refusal, cap reached) the call returns ok=False and
  the caller carries on with its deterministic result. It never raises.
- Every call is stored in llm_calls: model, prompt version, purpose, response time, validation result, tokens and
  cost. Its text is advice for a person to read; nothing here can place, change or approve a trade.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.domain.models import LLMCallRow
from app.logging_config import get_logger
from app.settings import ROOT
from app.storage.database import session_scope

log = get_logger("llm")
CONFIG = ROOT / "config" / "llm.yaml"

SYSTEM = ("You explain the results of a gold DEMO trading research app to its owner in plain English. You may "
          "explain and summarise; you may not change any verdict, number or rule you are given, recommend real-money "
          "trading, or present any result as a promise of profit. If the data says 'not enough evidence', say so.")


class Purpose(StrEnum):
    STRATEGY_DESIGN_REVIEW = "strategy_design_review"
    REJECTION_REPORT = "rejection_report"
    UNUSUAL_LOSS = "unusual_loss"
    WEEKLY_REPORT = "weekly_report"
    DATA_QUALITY_INCIDENT = "data_quality_incident"
    STRATEGY_DRIFT = "strategy_drift"
    VERSION_COMPARISON = "version_comparison"
    NEWS_SUMMARY = "news_summary"


@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    reason: str = ""                  # why ok is False: unavailable, rate_limited, error, invalid
    model: str = ""
    call_id: int | None = None


# transport(system, prompt, model, effort, max_tokens) -> (text, input_tokens, output_tokens)
Transport = Callable[[str, str, str, str, int], tuple[str, int, int]]


def anthropic_transport(api_key: str) -> Transport | None:
    """The real call through the official SDK, or None when the SDK or the key is missing."""
    if not api_key:
        return None
    try:
        import anthropic
    except ImportError:
        return None
    client = anthropic.Anthropic(api_key=api_key, max_retries=2, timeout=120.0)

    def call(system: str, prompt: str, model: str, effort: str, max_tokens: int) -> tuple[str, int, int]:
        kw: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "system": system,
                              "messages": [{"role": "user", "content": prompt}],
                              "output_config": {"effort": effort}}
        try:  # server-side refusal fallback when the installed SDK supports it
            msg = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
        except TypeError:
            msg = client.messages.create(**kw)
        if getattr(msg, "stop_reason", "") == "refusal":
            raise RuntimeError("model declined the request")
        text = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")
        return text, int(msg.usage.input_tokens), int(msg.usage.output_tokens)
    return call


class LLMClient:
    def __init__(self, sessions: sessionmaker[Session], transport: Transport | None,
                 config: Path | dict[str, Any] = CONFIG, clock: Callable[[], datetime] | None = None) -> None:
        self.sessions, self.transport = sessions, transport
        self.cfg = config if isinstance(config, dict) else yaml.safe_load(config.read_text())
        self.clock = clock or (lambda: datetime.now(UTC))

    def _blocked(self, s: Session, purpose: Purpose, now: datetime) -> str:
        p = self.cfg["purposes"].get(purpose.value)
        if p is None:
            return "purpose not allowed"
        day = int(s.scalar(select(func.count()).select_from(LLMCallRow).where(
            LLMCallRow.requested_at >= now - timedelta(days=1), LLMCallRow.validation != "skipped")) or 0)
        if day >= self.cfg["max_calls_per_day"]:
            return "daily cap reached"
        last = s.scalar(select(func.max(LLMCallRow.requested_at)).where(
            LLMCallRow.purpose == purpose.value, LLMCallRow.validation != "skipped"))
        if last is not None:
            last = last.replace(tzinfo=UTC) if last.tzinfo is None else last
            if now - last < timedelta(hours=float(p["min_gap_hours"])):
                return f"called less than {p['min_gap_hours']}h ago for this purpose"
        return ""

    def ask(self, purpose: Purpose, prompt: str, subject: str = "", must_mention: str = "") -> LLMResult:
        """One explanation. Returns ok=False (never raises) when unavailable, rate-limited, failing or invalid."""
        model = str(self.cfg["model"])
        pv = str((self.cfg["purposes"].get(purpose.value) or {}).get("prompt_version", "unknown"))
        now = self.clock()
        row = LLMCallRow(purpose=purpose.value, subject=subject[:128], model=model, prompt_version=pv,
                         requested_at=now, ok=False, validation="", input_tokens=0, output_tokens=0, cost_usd=0.0,
                         error="", response="")
        try:
            with session_scope(self.sessions) as s:
                blocked = "disabled in config/llm.yaml" if not self.cfg.get("enabled", True) else \
                    "no model configured (no key or SDK)" if self.transport is None else self._blocked(s, purpose, now)
                if blocked:
                    row.validation, row.error = "skipped", blocked
                    s.add(row)
                    return LLMResult(False, reason=blocked, model=model)
        except Exception as exc:  # even a database problem must not stop the deterministic system
            log.warning("llm_bookkeeping_failed", error=type(exc).__name__)
            return LLMResult(False, reason="bookkeeping failed", model=model)
        assert self.transport is not None
        try:
            text, tin, tout = self.transport(SYSTEM, prompt, model, str(self.cfg.get("effort", "medium")),
                                             int(self.cfg.get("max_output_tokens", 4000)))
            row.responded_at, row.input_tokens, row.output_tokens = self.clock(), tin, tout
            price = self.cfg.get("price_per_mtok") or {}
            row.cost_usd = round(tin * float(price.get("input", 0)) / 1e6 + tout * float(price.get("output", 0)) / 1e6,
                                 6)
            row.validation = validate(text, must_mention)
            row.ok, row.response = row.validation == "valid", text[:20000]
        except Exception as exc:  # unavailable: recorded, and the caller continues without it
            row.responded_at, row.validation, row.error = self.clock(), "error", f"{type(exc).__name__}: {exc}"[:500]
            log.warning("llm_call_failed", purpose=purpose.value, error=type(exc).__name__)
        try:
            with session_scope(self.sessions) as s:
                s.add(row)
                s.flush()
                cid = row.id
        except Exception:
            cid = None
        return LLMResult(row.ok, row.response if row.ok else "", "" if row.ok else row.validation, model, cid)


def validate(text: str, must_mention: str = "") -> str:
    """Cheap checks on the reply before anyone sees it."""
    t = (text or "").strip()
    if not t:
        return "empty"
    if len(t) > 12000:
        return "too long"
    low = t.lower()
    if any(p in low for p in ("guaranteed profit", "guaranteed return", "risk-free", "use real money")):
        return "forbidden claim"
    if must_mention and must_mention.lower() not in low:
        return f"does not state the verdict {must_mention!r}"
    return "valid"


def build_client(sessions: sessionmaker[Session], api_key: str) -> LLMClient:
    return LLMClient(sessions, anthropic_transport(api_key))
