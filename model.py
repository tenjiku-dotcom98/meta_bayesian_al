"""
model.py
--------
Bayesian Linear Regression model definition using PyMC.

Design decisions
~~~~~~~~~~~~~~~~
* Weakly-informative priors centred near the true scale of the data.
* Student-T likelihood (ν=4) instead of Gaussian — heavier tails make the
  model more robust to the mild nonlinearity in the generative process and
  gives calibration a harder / more realistic problem.
* All model construction is isolated here; inference lives in inference.py.
"""

from __future__ import annotations

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from data import Dataset


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_model(dataset: Dataset) -> pm.Model:
    """
    Construct a PyMC model for Bayesian linear regression.

    Model specification
    -------------------
        slope      ~ Normal(0, 2)
        intercept  ~ Normal(0, 2)
        sigma      ~ HalfNormal(1)          # observation noise scale
        mu         = slope * X + intercept
        y          ~ StudentT(nu=4, mu, sigma)

    The StudentT likelihood (ν = 4) is intentionally slightly misspecified
    relative to the Gaussian generative process — a realistic scenario where
    calibration analysis is genuinely informative.

    Parameters
    ----------
    dataset : Dataset
        The *current* labelled dataset.  Rebuilding the model from scratch
        on each active-learning step is clean and avoids PyMC shared-variable
        book-keeping headaches.

    Returns
    -------
    pm.Model — ready to be passed to inference.run_inference().
    """
    X_obs = dataset.X.astype(float)
    y_obs = dataset.y.astype(float)

    with pm.Model() as model:
        # ---- priors -------------------------------------------------------
        slope     = pm.Normal("slope",     mu=0.0, sigma=2.0)
        intercept = pm.Normal("intercept", mu=0.0, sigma=2.0)
        sigma     = pm.HalfNormal("sigma", sigma=1.0)

        # ---- linear predictor --------------------------------------------
        mu = slope * X_obs + intercept

        # ---- likelihood --------------------------------------------------
        # StudentT with fixed nu=4; robust to mild model misspecification.
        likelihood = pm.StudentT(          # noqa: F841  (registered in model)
            "y_obs",
            nu=4,
            mu=mu,
            sigma=sigma,
            observed=y_obs,
        )

    return model


# ---------------------------------------------------------------------------
# Posterior predictive helper
# ---------------------------------------------------------------------------

def posterior_predictive_samples(
    model: pm.Model,
    trace,                   # ArviZ InferenceData
    X_new: np.ndarray,
    n_samples: int = 500,
    seed: int = 0,
) -> np.ndarray:
    """
    Draw posterior predictive samples at arbitrary inputs X_new.

    We reconstruct μ from posterior slope / intercept draws and add
    StudentT noise draws — giving us the *full predictive distribution*
    (epistemic + aleatoric uncertainty), not just the posterior mean band.

    Parameters
    ----------
    model    : The PyMC model (used only for context).
    trace    : ArviZ InferenceData object from run_inference().
    X_new    : shape (m,) — query locations.
    n_samples: Number of posterior samples to draw (sub-sampled from trace).
    seed     : NumPy RNG seed.

    Returns
    -------
    samples : shape (n_samples, m) — predictive draws at each X_new location.
    """
    rng = np.random.default_rng(seed)

    # Flatten chain × draw dimensions
    post = trace.posterior
    slopes     = post["slope"].values.reshape(-1)
    intercepts = post["intercept"].values.reshape(-1)
    sigmas     = post["sigma"].values.reshape(-1)

    total = len(slopes)
    idx = rng.choice(total, size=min(n_samples, total), replace=False)

    slopes_s     = slopes[idx]       # (n_samples,)
    intercepts_s = intercepts[idx]
    sigmas_s     = sigmas[idx]

    # mu matrix: (n_samples, m)
    mu_matrix = np.outer(slopes_s, X_new) + intercepts_s[:, None]

    # StudentT noise (ν=4): draw via scale-mixture representation
    # T(ν) = N(0,1) / sqrt(Chi2(ν)/ν)
    nu = 4.0
    chi2_draws = rng.chisquare(nu, size=(len(idx), len(X_new)))
    z_draws    = rng.standard_normal(size=(len(idx), len(X_new)))
    t_noise    = z_draws / np.sqrt(chi2_draws / nu)

    samples = mu_matrix + sigmas_s[:, None] * t_noise  # (n_samples, m)
    return samples


def predictive_statistics(samples: np.ndarray) -> dict:
    """
    Summarise predictive samples into mean, std, and credible intervals.

    Parameters
    ----------
    samples : shape (n_samples, m)

    Returns
    -------
    dict with keys: mean, std, ci_lower_90, ci_upper_90,
                               ci_lower_50, ci_upper_50
    """
    return {
        "mean":        samples.mean(axis=0),
        "std":         samples.std(axis=0),
        "ci_lower_90": np.percentile(samples, 5,  axis=0),
        "ci_upper_90": np.percentile(samples, 95, axis=0),
        "ci_lower_50": np.percentile(samples, 25, axis=0),
        "ci_upper_50": np.percentile(samples, 75, axis=0),
    }
