"""How uncertain a backtest result is, in R (1R = the planned initial risk of a trade).

- bootstrap: resample the trades with replacement; a 90% range for the average R per trade, and the share of
  samples whose average is zero or below (roughly: how easily a no-edge strategy produces this result).
- Monte Carlo trade order: shuffle the order of the same trades; the median and 95th-percentile worst drawdown in R.
- multiple testing: when N variants were tried and the best is picked, the chance that at least one looks this good
  by luck is much higher than for one test. Reported for every run.

These ranges describe the PAST sample only. They are not a forecast and do not make future returns known.
"""

from __future__ import annotations

from typing import Any

import numpy as np

NOTE = ("Ranges describe the past sample only (resampling of the trades actually taken). They are not a forecast "
        "and do not make future returns known.")


def _r(values: Any) -> np.ndarray:
    x = np.asarray(list(values), dtype=float)
    return x[np.isfinite(x)]


def bootstrap(r_values: Any, samples: int = 2000, seed: int = 7, level: float = 0.90) -> dict[str, Any]:
    x = _r(r_values)
    if len(x) < 5:
        return {"expectancy_range_r": None, "share_not_positive": None, "samples": 0, "seed": seed,
                "note": "fewer than 5 trades: no range"}
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(samples, len(x)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"expectancy_range_r": [round(float(lo), 3), round(float(hi), 3)], "level": level,
            "share_not_positive": round(float((means <= 0).mean()), 3), "samples": samples, "seed": seed}


def max_drawdown_r(path: np.ndarray) -> float:
    eq = np.concatenate([[0.0], np.cumsum(path)])
    return float((np.maximum.accumulate(eq) - eq).max())


def trade_order(r_values: Any, samples: int = 2000, seed: int = 11) -> dict[str, Any]:
    x = _r(r_values)
    if len(x) < 5:
        return {"drawdown_r_median": None, "drawdown_r_p95": None, "samples": 0, "seed": seed}
    rng = np.random.default_rng(seed)
    dds = np.array([max_drawdown_r(rng.permutation(x)) for _ in range(samples)])
    return {"drawdown_r_actual": round(max_drawdown_r(x), 2), "drawdown_r_median": round(float(np.median(dds)), 2),
            "drawdown_r_p95": round(float(np.quantile(dds, 0.95)), 2), "samples": samples, "seed": seed}


def family_luck(share_not_positive: float | None, variants: int) -> float | None:
    """Chance that at least one of `variants` independent no-edge variants looks at least this good (a rough,
    conservative-direction warning; real variants are correlated, so treat it as an order of magnitude)."""
    if share_not_positive is None or variants < 1:
        return None
    return round(1 - (1 - share_not_positive) ** variants, 3)


def multiple_testing(variants: int) -> dict[str, Any]:
    return {"variants_tried": variants,
            "warning": (f"{variants} strategy/timeframe variants were evaluated in this run. Picking the best of many "
                        "variants overstates its edge (the best is partly luck). The full ranking is shown, not only "
                        "the top row; 'family luck' estimates how easily a no-edge variant would look this good."),
            "note": NOTE}
