# Meta-Bayesian Active Learning with Uncertainty Calibration

> A research-grade Python system that learns which data points to query next — guided not only by **how uncertain** the model is, but by **how reliably calibrated** that uncertainty is.

---

## Overview

This project implements a complete Bayesian active-learning pipeline with a novel **calibration-aware acquisition strategy**. Three strategies are compared across an iterative labelling loop:

| Strategy | Description |
|---|---|
| `random` | Uniform random selection (baseline) |
| `uncertainty` | Select highest predictive σ (classical) |
| `calibration_aware` | Select high σ *and* poorly calibrated regions (novel) |

---

## Project Structure

```
meta_bayesian_al/
│
├── data.py            # Synthetic dataset generation (nonlinear + heteroscedastic)
├── model.py           # Bayesian linear regression (PyMC, StudentT likelihood)
├── inference.py       # NUTS sampling, convergence diagnostics
├── calibration.py     # ECE, PICP, local calibration error
├── active_learning.py # Acquisition functions incl. calibration-aware strategy
├── visualization.py   # All Matplotlib plotting routines
├── main.py            # CLI orchestrator
└── requirements.txt
```

---

## Installation

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Running

```bash
# Full comparison (all 3 strategies, 10 AL iterations each)
python main.py

# Faster smoke-test (fewer iterations, one strategy)
python main.py --iterations 5 --strategy calibration_aware

# All options
python main.py --help
```

### CLI flags

| Flag | Default | Description |
|---|---|---|
| `--iterations` | `10` | Active-learning iterations per strategy |
| `--output-dir` | `outputs/` | Where to save plots |
| `--seed` | `42` | Global RNG seed |
| `--draws` | `800` | MCMC draws per chain |
| `--tune` | `400` | MCMC warmup steps |
| `--strategy` | `all` | `all`, `random`, `uncertainty`, `calibration_aware` |

---

## Module Guide

### `data.py`
Generates a **nonlinear heteroscedastic** regression task:

```
y = 1.5x + 0.3 + 0.4·sin(2x) + ε(x)
ε ~ N(0, σ(x))   with σ(x) growing slightly with |x|
```

The mild nonlinearity means a linear Bayesian model will be *slightly* misspecified — realistic and interesting for calibration analysis.

---

### `model.py`
Defines a PyMC **Bayesian linear regression** with a **StudentT(ν=4) likelihood** (robust to mild model misspecification):

```
slope     ~ Normal(0, 2)
intercept ~ Normal(0, 2)
sigma     ~ HalfNormal(1)
mu        = slope · x + intercept
y         ~ StudentT(ν=4, mu, sigma)
```

Also provides `posterior_predictive_samples()` and `predictive_statistics()` helpers.

---

### `inference.py`
Wraps PyMC's NUTS sampler with sane active-learning defaults. Provides:
- `run_inference()` — returns ArviZ InferenceData
- `check_convergence()` — R-hat diagnostic
- `posterior_means()` / `credible_interval()` — summary helpers

---

### `calibration.py`
The core research contribution. Implements:

**PICP** — Prediction Interval Coverage Probability
> What fraction of true values fall inside the α% interval?

**ECE** — Expected Calibration Error
> Mean |PICP(α) − α| over a grid of nominal levels. ECE=0 is perfect.

**Local Calibration Error (lce)**
> Per-point deviation of the empirical quantile from 0.5. This is the signal used by the adaptive acquisition function.

---

### `active_learning.py`
Three acquisition functions:

**Random** — Uniform baseline.

**Uncertainty** — `argmax σ_pred(x)` over the pool. Reduces epistemic uncertainty but ignores whether that uncertainty is trustworthy.

**Calibration-aware (novel)**:
```
Score(x) = σ(x)^β × (1 + γ · lce(x))
```
- `β=1.0` (linear scaling with σ)
- `γ=2.0` (calibration boost weight)

This multiplicative form gives a natural interpolation: setting `γ=0` recovers pure uncertainty sampling; `β=0` recovers pure calibration-error sampling.

---

### `visualization.py`
Six plot types saved automatically to `outputs/`:

| Plot | File |
|---|---|
| Posterior regression + uncertainty bands | `regression_{strategy}.png` |
| Calibration curves (all strategies) | `calibration_curve.png` |
| Uncertainty vs absolute error scatter | `uncertainty_vs_error_{strategy}.png` |
| ECE / PICP / RMSE over AL iterations | `al_history_{strategy}.png` |
| Final metric comparison bar chart | `strategy_comparison.png` |
| Acquisition score landscape | `acquisition_scores_iter{N}.png` |

---

## Research Extensions

### 1. Gaussian Process backbone
Replace the Bayesian linear model with a GP (e.g., via GPyTorch or tinygp) to handle nonlinearity natively. The calibration and acquisition modules are model-agnostic and require zero changes.

### 2. Batch active learning
Modify `select_next_point()` to return a *batch* of k points (e.g., using determinantal point processes or k-DPP for diversity-aware batching).

### 3. Recalibration post-processing
After each AL iteration, apply isotonic regression or Platt scaling to the predictive distribution and measure whether recalibration improves downstream ECE.

### 4. Meta-learning the acquisition weights
Treat (β, γ) as learnable hyperparameters updated by a meta-gradient signal: `∂ECE / ∂(β, γ)`. This closes the meta-learning loop mentioned in the project title.

### 5. Real datasets
Swap `data.py` for UCI regression benchmarks (Boston, Energy, Concrete) to benchmark against published Bayesian AL baselines.

### 6. Deep ensembles
Replace MCMC with an ensemble of neural networks as the uncertainty estimator. Compare calibration quality vs NUTS-based posteriors.

### 7. Multi-output / multi-fidelity
Extend to vector-valued outputs and fidelity-aware acquisition (query cheap approximations first, then expensive ground truth selectively).
