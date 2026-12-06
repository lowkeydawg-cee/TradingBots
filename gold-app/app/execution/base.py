"""Executors place DEMO orders only. Every executor checks the demo guard itself, so no caller can skip it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from app.domain.enums import ExitReason, TradingMode
from app.domain.errors import OrderRejectedError, SafetyError
from app.domain.schemas import OrderRequest, OrderResult, PositionView, Quote
from app.settings import Settings


def require_demo(settings: Settings) -> None:
    """Raises unless this process is in paper mode with DEMO_TRADING=true. Called before any order code runs."""
    if settings.mode is not TradingMode.PAPER:
        raise SafetyError(f"order code refused: TRADING_MODE is {settings.mode.value}, not paper")
    if not settings.demo_confirmed:
        raise SafetyError("order code refused: DEMO_TRADING is not exactly true")


def require_enabled(settings: Settings) -> None:
    if not settings.trading_enabled:
        raise OrderRejectedError(["kill switch: TRADING_ENABLED=false, no new orders"])


class Executor(ABC):
    name: str = "base"

    def __init__(self, settings: Settings) -> None:
        require_demo(settings)
        self.settings = settings

    @abstractmethod
    def submit(self, order: OrderRequest, quote: Quote) -> tuple[OrderResult, PositionView | None]:
        """Places one demo order with its stop attached. Returns the result and the opened position, if any."""

    @abstractmethod
    def open_positions(self) -> list[PositionView]:
        """Positions as the executor (or the demo broker) sees them."""

    @abstractmethod
    def update(self, quote: Quote, high: float | None = None, low: float | None = None,
               when: datetime | None = None) -> list[tuple[PositionView, float, ExitReason]]:
        """Marks open positions and closes those whose stop or target was reached. Returns what closed."""

    @abstractmethod
    def flatten(self, quote: Quote, reason: ExitReason = ExitReason.FLATTEN) -> list[tuple[PositionView, float]]:
        """Emergency: closes every open DEMO position at the current price. There is no live equivalent."""
