"""Position size from a fixed dollar risk and the stop distance. Invalid inputs raise, never guess."""

from __future__ import annotations

import math

from app.domain.errors import OrderRejectedError
from app.risk.limits import Instrument, RiskLimits


def size_units(entry: float, stop: float, risk_usd: float, limits: RiskLimits, instrument: Instrument,
               spread: float = 0.0) -> float:
    """Ounces so that hitting the stop (plus paying the spread) loses at most `risk_usd`.

    Rounded DOWN to the instrument's unit precision, so rounding can only reduce risk.
    """
    for name, v in (("entry", entry), ("stop", stop), ("risk", risk_usd), ("spread", spread)):
        if not isinstance(v, int | float) or not math.isfinite(v) or v < 0 or (name != "spread" and v <= 0):
            raise OrderRejectedError([f"invalid {name} for position sizing: {v!r}"])
    per_unit_loss = abs(entry - stop) * instrument.usd_per_unit_per_dollar + spread
    if per_unit_loss <= 0:
        raise OrderRejectedError(["stop distance is zero"])
    step = 10 ** -instrument.units_precision
    units = math.floor(risk_usd / per_unit_loss / step + 1e-9) * step
    units = round(min(units, limits.max_units), instrument.units_precision)
    if units < max(limits.min_units, instrument.min_units):
        raise OrderRejectedError([f"stop too wide: even {max(limits.min_units, instrument.min_units):g} oz would risk "
                                  f"${per_unit_loss * max(limits.min_units, instrument.min_units):,.2f}, "
                                  f"more than ${risk_usd:,.2f}"])
    if units * entry > limits.max_notional_usd:
        units = round(math.floor(limits.max_notional_usd / entry / step) * step, instrument.units_precision)
        if units < limits.min_units:
            raise OrderRejectedError(["position would exceed the notional limit"])
    return float(units)
