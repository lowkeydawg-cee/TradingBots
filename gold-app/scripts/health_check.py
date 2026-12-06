"""Exits 0 when the app is configured safely and its database answers; 1 otherwise. Prints no secrets.

    python scripts/health_check.py
"""

from __future__ import annotations

import json
import sys

import _bootstrap  # noqa: F401
from sqlalchemy import text

from app.domain.errors import GoldAppError
from app.settings import Settings, validate_startup
from app.storage.database import get_engine


def main() -> int:
    try:
        s = validate_startup(Settings())
    except GoldAppError as exc:
        print(json.dumps({"ok": False, "config": str(exc)}))
        return 1
    out: dict[str, object] = {"ok": True, **s.safe_summary()}
    try:
        with get_engine(s.database_url).connect() as conn:
            conn.execute(text("select 1"))
        out["database_ok"] = True
    except Exception as exc:
        out.update(ok=False, database_ok=False, database_error=type(exc).__name__)
    print(json.dumps(out))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
