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
    M10 = "M10"
    M15 = "M15"
    M30 = "M30"
    H1 = "H1"
    H4 = "H4"
    D = "D"

    @property
    def seconds(self) -> int:
        return {"M5": 300, "M10": 600, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400, "D": 86400}[self.value]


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


class DecisionState(StrEnum):
    """The exact outcome of one decision pass. Data problems are never reported as an ordinary NO_TRADE."""

    NO_TRADE_SETUP = "NO_TRADE_SETUP"              # data fine, the rules were not met
    NO_TRADE_RISK = "NO_TRADE_RISK"                # a setup, refused by the risk engine
    NO_TRADE_NEWS = "NO_TRADE_NEWS"                # inside a news blackout window
    NO_TRADE_SESSION = "NO_TRADE_SESSION"          # outside the allowed trading sessions
    DATA_UNAVAILABLE = "DATA_UNAVAILABLE"          # no candles, a gap, a provider error or sources disagree
    DATA_STALE = "DATA_STALE"                      # the newest candle is too old while the market is open
    SYSTEM_PAUSED = "SYSTEM_PAUSED"                # paused from the dashboard
    CANDIDATE_TRADE = "CANDIDATE_TRADE"            # rules and risk passed; no demo order (research or single source)
    PAPER_TRADE_APPROVED = "PAPER_TRADE_APPROVED"  # a demo order was filled
    PAPER_TRADE_REJECTED = "PAPER_TRADE_REJECTED"  # the demo executor refused the order


class DataStatus(StrEnum):
    OK = "OK"
    DEGRADED = "DEGRADED"              # usable, but something is off (e.g. the second source failed)
    STALE = "STALE"
    UNAVAILABLE = "UNAVAILABLE"
    MARKET_CLOSED = "MARKET_CLOSED"    # weekend or daily break: old candles are expected


class WorkerStatus(StrEnum):
    RUNNING = "RUNNING"
    PAUSED_STALE_DATA = "PAUSED_STALE_DATA"
    PAUSED_BROKER_ERROR = "PAUSED_BROKER_ERROR"
    PAUSED_MANUAL = "PAUSED_MANUAL"
    STOPPED = "STOPPED"
    RECOVERING = "RECOVERING"
