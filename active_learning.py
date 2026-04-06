"""
active_learning.py
------------------
Acquisition functions for the active-learning loop.

Three strategies are implemented and compared in main.py:

1. Random sampling          — baseline; selects a pool point at random.

2. Uncertainty sampling     — classical approach; selects the pool point
                               with highest predictive standard deviation.
                               Good at reducing epistemic uncertainty but
                               ignores *whether that uncertainty is reliable*.

3. Calibration-aware sampling (novel) — scores each candidate by a
   combination of (a) predictive uncertainty and (b) local calibration
   error.  The intuition: we want to gather data where the model is not
   only unsure but also *miscalibrated* — because new data there will
   simultaneously shrink uncertainty AND improve reliability.

   Score(x) = σ_pred(x)^β × (1 + γ · lce(x))

   where
     σ_pred  = predictive std at x
     lce     = local calibration error interpolated to x
     β, γ    = tunable weights (defaults: β=1.0, γ=2.0)

   This multiplicative form ensures:
   * A highly uncertain but well-calibrated point still scores highly.
   * A poorly calibrated but low-uncertainty point gets a moderate boost.
   * The interaction term rewards points that are *both* uncertain AND
     miscalibrated most strongly.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d
from enum import Enum
from typing import Callable, Optional, Tuple

from calibration import CalibrationResult


# ---------------------------------------------------------------------------
# Strategy enum
# ---------------------------------------------------------------------------

class Strategy(str, Enum):
    RANDOM             = "random"
    UNCERTAINTY        = "uncertainty"
    CALIBRATION_AWARE  = "calibration_aware"


# ---------------------------------------------------------------------------
# Individual acquisition functions
# ---------------------------------------------------------------------------

def random_acquisition(
    X_pool: np.ndarray,
    *,
    rng: np.random.Generator,
    **kwargs,
) -> int:
    """Return the index of a uniformly random pool point."""
    return int(rng.integers(len(X_pool)))


def uncertainty_acquisition(
    X_pool: np.ndarray,
    predictive_std_pool: np.ndarray,
    **kwargs,
) -> int:
    """
    Select the pool point with maximum predictive standard deviation.

    Parameters
    ----------
    X_pool              : shape (m,)
    predictive_std_pool : shape (m,) — σ_pred at each pool point.

    Returns
    -------
    Index of the selected point in X_pool.
    """
    return int(np.argmax(predictive_std_pool))


def calibration_aware_acquisition(
    X_pool: np.ndarray,
    predictive_std_pool: np.ndarray,
    calibration_result: CalibrationResult,
    X_test: np.ndarray,
    beta: float = 1.0,
    gamma: float = 2.0,
    **kwargs,
) -> int:
    """
    Novel calibration-aware acquisition function.

    Combines predictive uncertainty with local calibration error via a
    multiplicative scoring rule:

        Score(x) = σ(x)^β × (1 + γ × lce(x))

    The local calibration error (lce) is defined on X_test; we interpolate
    it to X_pool using a cubic spline so that any pool point can be scored.

    Parameters
    ----------
    X_pool              : shape (m,)
    predictive_std_pool : shape (m,) — σ_pred at each pool point.
    calibration_result  : CalibrationResult from the latest audit.
    X_test              : shape (t,) — test grid on which lce is defined.
    beta                : Exponent on σ.  beta=1 → linear; beta>1 → amplifies
                          high-uncertainty regions.
    gamma               : Weight on calibration error term.  gamma=0 → reduces
                          to pure uncertainty sampling.

    Returns
    -------
    Index of the selected point in X_pool.
    """
    lce_test = calibration_result.local_calib_error  # shape (t,)

    # Interpolate lce from test grid to pool locations
    interpolator = interp1d(
        X_test, lce_test,
        kind="linear",
        bounds_error=False,
        fill_value=(lce_test[0], lce_test[-1]),
    )
    lce_pool = interpolator(X_pool)          # shape (m,)

    # Scoring rule
    scores = (predictive_std_pool ** beta) * (1.0 + gamma * lce_pool)

    return int(np.argmax(scores))


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def select_next_point(
    strategy: Strategy,
    X_pool: np.ndarray,
    predictive_std_pool: np.ndarray,
    calibration_result: Optional[CalibrationResult],
    X_test: np.ndarray,
    rng: np.random.Generator,
    beta: float = 1.0,
    gamma: float = 2.0,
) -> Tuple[int, float]:
    """
    Select the next query point from the pool according to strategy.

    Returns
    -------
    (pool_index, selected_x_value)
    """
    if strategy == Strategy.RANDOM:
        idx = random_acquisition(X_pool, rng=rng)

    elif strategy == Strategy.UNCERTAINTY:
        idx = uncertainty_acquisition(X_pool, predictive_std_pool)

    elif strategy == Strategy.CALIBRATION_AWARE:
        if calibration_result is None:
            # Fallback to uncertainty on first iteration before audit exists
            idx = uncertainty_acquisition(X_pool, predictive_std_pool)
        else:
            idx = calibration_aware_acquisition(
                X_pool,
                predictive_std_pool,
                calibration_result,
                X_test,
                beta=beta,
                gamma=gamma,
            )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return idx, float(X_pool[idx])


# ---------------------------------------------------------------------------
# Acquisition score inspector (for visualization)
# ---------------------------------------------------------------------------

def acquisition_scores(
    strategy: Strategy,
    X_query: np.ndarray,
    predictive_std: np.ndarray,
    calibration_result: Optional[CalibrationResult],
    X_test: np.ndarray,
    beta: float = 1.0,
    gamma: float = 2.0,
) -> np.ndarray:
    """
    Compute raw acquisition scores at X_query for visualisation purposes.

    Returns
    -------
    scores : shape (len(X_query),)
    """
    if strategy == Strategy.RANDOM:
        return np.ones(len(X_query))

    elif strategy == Strategy.UNCERTAINTY:
        return predictive_std.copy()

    elif strategy == Strategy.CALIBRATION_AWARE:
        if calibration_result is None:
            return predictive_std.copy()
        lce_test = calibration_result.local_calib_error
        interp = interp1d(
            X_test, lce_test,
            kind="linear",
            bounds_error=False,
            fill_value=(lce_test[0], lce_test[-1]),
        )
        lce_q = interp(X_query)
        return (predictive_std ** beta) * (1.0 + gamma * lce_q)

    raise ValueError(f"Unknown strategy: {strategy}")
