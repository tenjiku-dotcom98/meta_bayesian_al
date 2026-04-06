"""
calibration.py
--------------
Uncertainty calibration analysis for predictive distributions.

The key question this module answers:
    "When the model says it is 90% confident, is it correct 90% of the time?"

Metrics implemented
~~~~~~~~~~~~~~~~~~~
1. PICP  — Prediction Interval Coverage Probability
           Fraction of test points whose true value falls inside the α% PI.
           A well-calibrated model has PICP ≈ α for all α.

2. ECE   — Expected Calibration Error
           Mean absolute deviation between nominal coverage levels and
           empirical coverage, averaged across a grid of α values.
           ECE = 0 ⟹ perfect calibration.

3. Sharpness — Mean width of the 90% predictive interval.
           A useful secondary metric: we want low ECE *and* narrow intervals.

4. Calibration curve — (nominal_coverage, empirical_coverage) pairs
           for plotting.

5. Local calibration error — per-region breakdown to identify *where*
   the model is over- or under-confident.  This feeds the adaptive
   sampling strategy in active_learning.py.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Sequence


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    """Full calibration audit for a single model checkpoint."""

    picp_90: float           # Coverage at nominal 90%
    picp_50: float           # Coverage at nominal 50%
    ece: float               # Expected Calibration Error
    sharpness: float         # Mean width of 90% PI
    nominal_levels: np.ndarray     # shape (K,)  — the α grid used
    empirical_coverage: np.ndarray # shape (K,)  — observed coverage at each α
    # Per-point squared calibration error (used for adaptive sampling)
    local_calib_error: np.ndarray  # shape (m,)  — one value per test point


# ---------------------------------------------------------------------------
# Core metric functions
# ---------------------------------------------------------------------------

def compute_picp(
    samples: np.ndarray,
    y_true: np.ndarray,
    alpha: float = 0.90,
) -> float:
    """
    Prediction Interval Coverage Probability at level alpha.

    Parameters
    ----------
    samples : shape (S, m) — posterior predictive draws.
    y_true  : shape (m,)   — true observations.
    alpha   : Nominal coverage level (0 < alpha < 1).

    Returns
    -------
    Empirical coverage fraction — ideally close to alpha.
    """
    lower_pct = 100.0 * (1.0 - alpha) / 2.0
    upper_pct = 100.0 * (1.0 + alpha) / 2.0
    lower = np.percentile(samples, lower_pct, axis=0)
    upper = np.percentile(samples, upper_pct, axis=0)
    covered = (y_true >= lower) & (y_true <= upper)
    return float(covered.mean())


def compute_ece(
    samples: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 20,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Expected Calibration Error over a grid of nominal coverage levels.

    ECE = (1/K) * Σ_k |PICP(α_k) - α_k|

    Parameters
    ----------
    samples : shape (S, m)
    y_true  : shape (m,)
    n_bins  : Number of nominal coverage levels to evaluate.

    Returns
    -------
    ece            : scalar ECE value.
    nominal_levels : shape (n_bins,) — the α grid.
    empirical_cov  : shape (n_bins,) — observed coverage at each α.
    """
    nominal_levels = np.linspace(0.05, 0.95, n_bins)
    empirical_cov  = np.array([
        compute_picp(samples, y_true, alpha=a) for a in nominal_levels
    ])
    ece = float(np.abs(empirical_cov - nominal_levels).mean())
    return ece, nominal_levels, empirical_cov


def compute_sharpness(samples: np.ndarray, alpha: float = 0.90) -> float:
    """
    Mean width of the alpha-level predictive interval.
    Smaller is better (given adequate coverage).
    """
    lower_pct = 100.0 * (1.0 - alpha) / 2.0
    upper_pct = 100.0 * (1.0 + alpha) / 2.0
    lower = np.percentile(samples, lower_pct, axis=0)
    upper = np.percentile(samples, upper_pct, axis=0)
    return float((upper - lower).mean())


def compute_local_calibration_error(
    samples: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> np.ndarray:
    """
    Per-point local calibration error.

    For each test point j, we compute the empirical quantile of y_true[j]
    under the predictive distribution at j.  The *local calibration error*
    at j is then defined as:

        lce[j] = |q_empirical[j] - 0.5|

    A value near 0 means the true observation is near the predictive median
    (neither in a tail that's too fat nor too thin).
    A value near 0.5 means the true observation is near the 0th or 100th
    percentile — the model is drastically over/under-confident at that point.

    This asymmetric signal (directional miscalibration per point) is exactly
    what the adaptive sampling strategy in active_learning.py exploits.

    Parameters
    ----------
    samples : shape (S, m)
    y_true  : shape (m,)
    n_bins  : unused (kept for API consistency; retained for future binning)

    Returns
    -------
    lce : shape (m,) — local calibration error per test point.
    """
    S = samples.shape[0]
    # For each point j, count how many samples are below y_true[j]
    empirical_quantiles = (samples < y_true[None, :]).mean(axis=0)  # (m,)
    # Deviation from the ideal quantile of 0.5 (median)
    lce = np.abs(empirical_quantiles - 0.5)
    return lce


# ---------------------------------------------------------------------------
# High-level audit
# ---------------------------------------------------------------------------

def calibration_audit(
    samples: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 20,
) -> CalibrationResult:
    """
    Run full calibration audit.

    Parameters
    ----------
    samples : shape (S, m) — posterior predictive draws at test points.
    y_true  : shape (m,)   — true values at test points.
    n_bins  : Number of nominal levels for ECE computation.

    Returns
    -------
    CalibrationResult dataclass.
    """
    picp_90 = compute_picp(samples, y_true, alpha=0.90)
    picp_50 = compute_picp(samples, y_true, alpha=0.50)
    ece, nominal, empirical = compute_ece(samples, y_true, n_bins=n_bins)
    sharpness = compute_sharpness(samples, alpha=0.90)
    local_ce  = compute_local_calibration_error(samples, y_true)

    return CalibrationResult(
        picp_90=picp_90,
        picp_50=picp_50,
        ece=ece,
        sharpness=sharpness,
        nominal_levels=nominal,
        empirical_coverage=empirical,
        local_calib_error=local_ce,
    )


def print_calibration_report(result: CalibrationResult, label: str = "") -> None:
    """Print a formatted calibration summary to stdout."""
    prefix = f"[{label}] " if label else ""
    print(f"\n{'─'*55}")
    print(f"  {prefix}Calibration Report")
    print(f"{'─'*55}")
    print(f"  PICP @ 90%  : {result.picp_90:.4f}  (ideal = 0.9000)")
    print(f"  PICP @ 50%  : {result.picp_50:.4f}  (ideal = 0.5000)")
    print(f"  ECE         : {result.ece:.4f}  (ideal = 0.0000)")
    print(f"  Sharpness   : {result.sharpness:.4f}  (mean 90% PI width)")
    print(f"{'─'*55}\n")
