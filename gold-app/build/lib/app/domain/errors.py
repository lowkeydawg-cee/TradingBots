"""Errors. Safety errors are their own type so callers can never mistake them for a passing check."""

from __future__ import annotations


class GoldAppError(Exception):
    """Base class for every error this application raises on purpose."""


class SafetyError(GoldAppError):
    """A safety rule refused to go on. The application fails closed on these."""


class LiveTradingDisabledError(SafetyError):
    def __init__(self) -> None:
        super().__init__("Live trading is intentionally disabled in Version 1.")


class ConfigurationError(GoldAppError):
    """Settings are missing or contradictory."""


class DataQualityError(GoldAppError):
    """Market data is missing, stale or malformed."""


class OrderRejectedError(GoldAppError):
    """An order was refused before it reached any executor."""

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = reasons
        super().__init__("; ".join(reasons))


class DuplicateOrderError(OrderRejectedError):
    def __init__(self, client_order_id: str) -> None:
        super().__init__([f"duplicate client order id {client_order_id}"])
        self.client_order_id = client_order_id


class BrokerError(GoldAppError):
    """The demo broker answered with an error."""
