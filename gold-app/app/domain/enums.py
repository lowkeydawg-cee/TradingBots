from __future__ import annotations

from enum import StrEnum

INSTRUMENT = "XAU_USD"


class TradingMode(StrEnum):
    RESEARCH = "research"   # data, analysis, backtests and proposals; no order code ever runs
    PAPER = "paper"         # demo orders, only with DEMO_TRADING=true
    LIVE = "live"           # always refused in Version 1


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1


class Decision(StrEnum):
    BUY = "BUY"
    SELL = "SELL"
    NO_TRADE = "NO_TRADE"


class Granularity(StrEnum):
    M5 = "M5"
    M15 = "M15"
    H1 = "H1"
    H4 = "H4"
    D = "D"

    @property
    def seconds(self) -> int:
        return {"M5": 300, "M15": 900, "H1": 3600, "H4": 14400, "D": 86400}[self.value]


class OrderStatus(StrEnum):
    REJECTED = "REJECTED"
    SUBMITTED = "SUBMITTED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"


class PositionStatus(StrEnum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"


class ExitReason(StrEnum):
    STOP = "STOP"
    TARGET = "TARGET"
    FLATTEN = "FLATTEN"
    TIME = "TIME"
    END_OF_TEST = "END_OF_TEST"


class Regime(StrEnum):
    TREND_UP = "TREND_UP"
    TREND_DOWN = "TREND_DOWN"
    RANGE = "RANGE"
    VOLATILE = "VOLATILE"
    UNKNOWN = "UNKNOWN"
