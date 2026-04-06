"""
inference.py
------------
MCMC inference engine wrapping PyMC's NUTS sampler.

Responsibilities
~~~~~~~~~~~~~~~~
* Run NUTS sampling with sane defaults for the active-learning loop.
* Provide a lightweight convergence check (R-hat + ESS).
* Cache / return ArviZ InferenceData objects so downstream modules
  (calibration, visualization) can consume rich diagnostics.
"""

from __future__ import annotations

import warnings
import logging
from typing import Optional

import numpy as np
import pymc as pm
import arviz as az

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sampler defaults
# ---------------------------------------------------------------------------

SAMPLER_DEFAULTS = dict(
    draws=1000,
    tune=500,
    chains=2,
    target_accept=0.9,
    progressbar=False,   # suppressed for clean CLI output; flip to True if debugging
    return_inferencedata=True,
    random_seed=42,
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_inference(
    model: pm.Model,
    draws: int = 1000,
    tune: int = 500,
    chains: int = 2,
    target_accept: float = 0.9,
    random_seed: int = 42,
    progressbar: bool = False,
) -> az.InferenceData:
    """
    Run NUTS sampling on a pre-built PyMC model.

    Parameters
    ----------
    model         : PyMC model (from model.build_model).
    draws         : Posterior draws per chain.
    tune          : Warmup / adaptation steps.
    chains        : Number of independent Markov chains.
    target_accept : Dual-averaging target acceptance rate.
    random_seed   : Reproducibility seed.
    progressbar   : Show tqdm bar (noisy in automated runs).

    Returns
    -------
    ArviZ InferenceData with posterior + sample_stats groups.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # suppress PyMC/pytensor noise

        with model:
            trace = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                target_accept=target_accept,
                progressbar=progressbar,
                return_inferencedata=True,
                random_seed=random_seed,
                nuts_sampler="pymc",
            )

    return trace


def convergence_summary(trace: az.InferenceData) -> dict:
    """
    Compute R-hat and bulk/tail ESS for each parameter.

    Returns a dict mapping param_name → {rhat, ess_bulk, ess_tail}.
    R-hat < 1.01 and ESS > 400 are considered acceptable.
    """
    summary = az.summary(trace, round_to=4)
    result = {}
    for param in summary.index:
        result[param] = {
            "rhat":      float(summary.loc[param, "r_hat"]),
            "ess_bulk":  float(summary.loc[param, "ess_bulk"]),
            "ess_tail":  float(summary.loc[param, "ess_tail"]),
        }
    return result


def check_convergence(trace: az.InferenceData, rhat_threshold: float = 1.05) -> bool:
    """
    Return True if all R-hat values are below threshold.

    Uses a lenient 1.05 threshold (vs the strict 1.01) because
    active-learning iterations run short chains by design.
    """
    summary = convergence_summary(trace)
    rhats = [v["rhat"] for v in summary.values()]
    ok = all(r < rhat_threshold for r in rhats if not np.isnan(r))
    if not ok:
        bad = {k: v["rhat"] for k, v in summary.items() if v["rhat"] >= rhat_threshold}
        logger.warning("Convergence warning — R-hat >= %.2f for: %s", rhat_threshold, bad)
    return ok


def posterior_means(trace: az.InferenceData) -> dict:
    """
    Extract posterior mean for each scalar variable.

    Returns
    -------
    dict mapping variable name → float mean.
    """
    post = trace.posterior
    return {
        var: float(post[var].values.mean())
        for var in post.data_vars
    }


def credible_interval(trace: az.InferenceData, var: str, prob: float = 0.90) -> tuple:
    """
    Return (lower, upper) HDI credible interval for a scalar variable.
    """
    hdi = az.hdi(trace, hdi_prob=prob)
    lo = float(hdi[var].values[0])
    hi = float(hdi[var].values[1])
    return lo, hi
