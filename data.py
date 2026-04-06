"""
data.py
-------
Synthetic dataset generation for Meta-Bayesian Active Learning.

Generates a nonlinear (sine-corrupted linear) regression task with
heteroscedastic noise — more interesting than plain linear data and
stresses the calibration module in realistic ways.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    """Immutable snapshot of (X, y) pairs used throughout the pipeline."""

    X: np.ndarray          # shape (n,)  — 1-D input
    y: np.ndarray          # shape (n,)  — scalar output
    X_pool: np.ndarray     # shape (m,)  — unlabelled candidate pool
    X_test: np.ndarray     # shape (t,)  — held-out evaluation grid
    y_test: np.ndarray     # shape (t,)  — noiseless ground-truth on test grid
    true_slope: float = 1.5
    true_intercept: float = 0.3
    noise_std: float = 0.5

    # ---- derived helpers --------------------------------------------------

    @property
    def n(self) -> int:
        return len(self.X)

    def add_point(self, x_new: float, y_new: float) -> "Dataset":
        """Return a *new* Dataset with one additional labelled point."""
        return Dataset(
            X=np.append(self.X, x_new),
            y=np.append(self.y, y_new),
            X_pool=self.X_pool,
            X_test=self.X_test,
            y_test=self.y_test,
            true_slope=self.true_slope,
            true_intercept=self.true_intercept,
            noise_std=self.noise_std,
        )


# ---------------------------------------------------------------------------
# True generative model
# ---------------------------------------------------------------------------

def _true_function(x: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """
    Nonlinear target: y = slope * x + intercept + 0.4 * sin(2x)

    The sine term is mild enough that a linear Bayesian model can still fit
    the bulk of the signal, but the residual nonlinearity gives the
    calibration module something genuine to chew on.
    """
    return slope * x + intercept + 0.4 * np.sin(2.0 * x)


def _heteroscedastic_noise(x: np.ndarray, base_std: float, rng: np.random.Generator) -> np.ndarray:
    """
    Noise that grows slightly with |x|, mimicking real sensor drift.
    σ(x) = base_std * (1 + 0.3 * |x| / max(|x|))
    """
    scale = base_std * (1.0 + 0.3 * np.abs(x) / (np.abs(x).max() + 1e-8))
    return rng.normal(0.0, scale)


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def make_dataset(
    n_init: int = 8,
    n_pool: int = 200,
    n_test: int = 300,
    x_range: Tuple[float, float] = (-3.0, 3.0),
    true_slope: float = 1.5,
    true_intercept: float = 0.3,
    noise_std: float = 0.5,
    seed: int = 42,
) -> Dataset:
    """
    Build a synthetic regression dataset.

    Parameters
    ----------
    n_init   : Number of labelled points to start active learning with.
    n_pool   : Size of the unlabelled candidate pool.
    n_test   : Number of test points (noiseless, on a regular grid).
    x_range  : (low, high) input range.
    true_slope / true_intercept / noise_std : generative parameters.
    seed     : RNG seed for reproducibility.

    Returns
    -------
    Dataset dataclass.
    """
    rng = np.random.default_rng(seed)

    lo, hi = x_range

    # ---- unlabelled pool: random scatter across the domain ----------------
    X_pool = rng.uniform(lo, hi, size=n_pool)
    X_pool.sort()

    # ---- initial labelled set: small, somewhat clustered to give the
    #      active learner something meaningful to do
    X_init = rng.uniform(lo, hi, size=n_init)
    noise_init = _heteroscedastic_noise(X_init, noise_std, rng)
    y_init = _true_function(X_init, true_slope, true_intercept) + noise_init

    # ---- noiseless test grid ----------------------------------------------
    X_test = np.linspace(lo, hi, n_test)
    y_test = _true_function(X_test, true_slope, true_intercept)

    return Dataset(
        X=X_init,
        y=y_init,
        X_pool=X_pool,
        X_test=X_test,
        y_test=y_test,
        true_slope=true_slope,
        true_intercept=true_intercept,
        noise_std=noise_std,
    )


def label_point(x: float, dataset: Dataset, seed: int | None = None) -> float:
    """
    Oracle: query the true (noisy) label for a new point.

    In a real experiment this would call a physical sensor or annotation
    pipeline.  Here we just evaluate the generative model.
    """
    rng = np.random.default_rng(seed)
    noise = _heteroscedastic_noise(np.array([x]), dataset.noise_std, rng)
    return float(_true_function(np.array([x]), dataset.true_slope, dataset.true_intercept) + noise)
