"""Structured JSON logging that scrubs secrets before anything is written."""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

SECRET_KEYS = re.compile(r"(token|secret|password|passwd|authorization|api[_-]?key|cookie)", re.I)
SECRET_VALUES = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.I),
    re.compile(r"(://[^:/@\s]+:)[^@\s]+(@)"),                     # passwords inside URLs
    re.compile(r"([?&](?:token|api_key|apikey|password)=)[^&\s]+", re.I),
]
MASK = "***"


def scrub(value: Any) -> Any:
    """Masks secrets in strings, dicts and lists (recursively)."""
    if isinstance(value, str):
        for pattern in SECRET_VALUES:
            value = pattern.sub(lambda m: m.group(1) + MASK + (m.group(2) if m.lastindex == 2 else ""), value)
        return value
    if isinstance(value, dict):
        return {k: (MASK if isinstance(k, str) and SECRET_KEYS.search(k) else scrub(v)) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(scrub(v) for v in value)
    return value


def _scrub_processor(_: Any, __: str, event_dict: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    return scrub(event_dict)


class _ScrubFilter(logging.Filter):
    """For plain stdlib loggers (httpx, uvicorn...): masks secrets in the rendered message."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = scrub(record.getMessage())
        record.args = ()
        return True


def configure_logging(level: str = "INFO", json: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(_ScrubFilter())
    logging.basicConfig(level=level.upper(), handlers=[handler], format="%(message)s", force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)               # it logs full URLs
    renderer: Any = structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer(colors=False)
    structlog.configure(
        processors=[structlog.contextvars.merge_contextvars, structlog.processors.add_log_level,
                    structlog.processors.TimeStamper(fmt="iso", utc=True), _scrub_processor,
                    structlog.processors.format_exc_info, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        logger_factory=structlog.PrintLoggerFactory(), cache_logger_on_first_use=False)


def get_logger(name: str = "gold") -> Any:
    return structlog.get_logger(name)
