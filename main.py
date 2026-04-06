"""
main.py
-------
Meta-Bayesian Active Learning with Uncertainty Calibration
==========================================================

Entry point.  Run with:

    python main.py [--iterations N] [--output-dir PATH] [--seed INT]

What this script does
~~~~~~~~~~~~~~~~~~~~~
1. Generate a synthetic regression dataset (data.py).
2. For each of three acquisition strategies in parallel:
       • random
       • uncertainty-based
       • calibration-aware  (novel)
   run an active-learning loop:
       a. Build + sample Bayesian model on current labelled set.
       b. Compute posterior predictive statistics on test grid.
       c. Run calibration audit.
       d. Select next query point via the strategy.
       e. Label it via the oracle and add to the dataset.
       f. Log ECE / PICP / RMSE for the iteration.
3. After the loop, generate all visualisation plots and print a
   final comparison table.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

# ---------------------------------------------------------------------------
# Project modules
# ---------------------------------------------------------------------------
from data          import make_dataset, label_point, Dataset
from model         import build_model, posterior_predictive_samples, predictive_statistics
from inference     import run_inference, check_convergence, posterior_means
from calibration   import calibration_audit, print_calibration_report, CalibrationResult
from active_learning import Strategy, select_next_point, acquisition_scores
from visualization import (
    plot_regression,
    plot_calibration_curve,
    plot_uncertainty_vs_error,
    plot_al_history,
    plot_strategy_comparison,
    plot_acquisition_scores,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

# Suppress PyMC / pytensor / numba chatter
for noisy in ("pymc", "pytensor", "numexpr", "numba"):
    logging.getLogger(noisy).setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# RMSE helper
# ---------------------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ---------------------------------------------------------------------------
# Single active-learning run
# ---------------------------------------------------------------------------

def run_al_loop(
    strategy: Strategy,
    base_dataset: Dataset,
    n_iterations: int,
    output_dir: str,
    rng: np.random.Generator,
    draws: int = 800,
    tune: int = 400,
) -> Dict:
    """
    Execute one full active-learning loop for a given strategy.

    Returns
    -------
    dict with keys:
        history       — {ece, picp_90, rmse}  per iteration
        final_dataset — Dataset at end of loop
        final_trace   — ArviZ InferenceData (last iteration)
        final_calib   — CalibrationResult (last iteration)
        final_pred    — predictive stats dict on X_test
        final_samples — predictive sample matrix on X_test
    """
    sname = strategy.value
    log.info("=" * 60)
    log.info(f"  Strategy: {sname.upper()}")
    log.info("=" * 60)

    dataset    = base_dataset           # current labelled set (immutable updates)
    calib: CalibrationResult | None = None
    history: Dict[str, List[float]] = {"ece": [], "picp_90": [], "rmse": []}

    trace = None
    pred_stats = None
    samples = None

    for iteration in range(1, n_iterations + 1):
        t0 = time.time()
        log.info(f"  [{sname}] Iteration {iteration}/{n_iterations}  |  n_train={dataset.n}")

        # ---- 1. Build + sample model ---------------------------------------
        model = build_model(dataset)
        trace = run_inference(model, draws=draws, tune=tune, chains=2, random_seed=int(rng.integers(1e6)))
        check_convergence(trace)

        # ---- 2. Posterior predictive on test grid --------------------------
        samples = posterior_predictive_samples(
            model, trace, dataset.X_test, n_samples=600, seed=int(rng.integers(1e6))
        )
        pred_stats = predictive_statistics(samples)

        # ---- 3. Calibration audit -----------------------------------------
        calib = calibration_audit(samples, dataset.y_test)
        r = rmse(dataset.y_test, pred_stats["mean"])

        history["ece"].append(calib.ece)
        history["picp_90"].append(calib.picp_90)
        history["rmse"].append(r)

        log.info(
            f"    ECE={calib.ece:.4f}  PICP90={calib.picp_90:.4f}  "
            f"RMSE={r:.4f}  t={time.time()-t0:.1f}s"
        )

        # ---- 4. Select next query point -----------------------------------
        # Compute predictive std at *pool* locations for acquisition
        pool_samples = posterior_predictive_samples(
            model, trace, dataset.X_pool, n_samples=400, seed=int(rng.integers(1e6))
        )
        pool_std = pool_samples.std(axis=0)

        idx, x_new = select_next_point(
            strategy=strategy,
            X_pool=dataset.X_pool,
            predictive_std_pool=pool_std,
            calibration_result=calib,
            X_test=dataset.X_test,
            rng=rng,
        )

        # ---- 5. Label via oracle + update dataset -------------------------
        y_new = label_point(x_new, dataset, seed=int(rng.integers(1e6)))
        dataset = dataset.add_point(x_new, y_new)
        log.info(f"    Selected x={x_new:.3f}  →  y={y_new:.3f}")

    # ---- Final regression plot --------------------------------------------
    log.info(f"  [{sname}] Generating regression plot ...")
    plot_regression(
        X_train=dataset.X,
        y_train=dataset.y,
        X_test=dataset.X_test,
        y_test=dataset.y_test,
        pred_stats=pred_stats,
        posterior_samples=samples,
        output_dir=output_dir,
        label=sname,
    )

    # ---- Uncertainty vs error plot ----------------------------------------
    abs_err = np.abs(dataset.y_test - pred_stats["mean"])
    plot_uncertainty_vs_error(
        predictive_std=pred_stats["std"],
        abs_errors=abs_err,
        output_dir=output_dir,
        label=sname,
    )

    # ---- AL history plot --------------------------------------------------
    plot_al_history(history, output_dir, strategy_name=sname)

    return {
        "history":        history,
        "final_dataset":  dataset,
        "final_trace":    trace,
        "final_calib":    calib,
        "final_pred":     pred_stats,
        "final_samples":  samples,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Meta-Bayesian Active Learning with Uncertainty Calibration"
    )
    parser.add_argument("--iterations",  type=int, default=10,
                        help="Number of active-learning iterations per strategy (default: 10)")
    parser.add_argument("--output-dir",  type=str, default="outputs",
                        help="Directory to save plots (default: outputs/)")
    parser.add_argument("--seed",        type=int, default=42,
                        help="Global random seed (default: 42)")
    parser.add_argument("--draws",       type=int, default=800,
                        help="MCMC draws per chain (default: 800)")
    parser.add_argument("--tune",        type=int, default=400,
                        help="MCMC tuning steps (default: 400)")
    parser.add_argument("--strategy",    type=str, default="all",
                        choices=["all", "random", "uncertainty", "calibration_aware"],
                        help="Which strategy to run (default: all)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # ---- Setup ------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print("\n" + "═" * 62)
    print("  Meta-Bayesian Active Learning with Uncertainty Calibration")
    print("═" * 62)
    print(f"  Iterations : {args.iterations}")
    print(f"  Output dir : {args.output_dir}")
    print(f"  MCMC draws : {args.draws}  |  tune: {args.tune}")
    print(f"  Seed       : {args.seed}")
    print("═" * 62 + "\n")

    # ---- Dataset ----------------------------------------------------------
    log.info("Generating synthetic dataset ...")
    base_dataset = make_dataset(
        n_init=8,
        n_pool=200,
        n_test=300,
        x_range=(-3.0, 3.0),
        seed=args.seed,
    )
    log.info(
        f"  n_init={base_dataset.n}  |  pool={len(base_dataset.X_pool)}  "
        f"|  test={len(base_dataset.X_test)}"
    )

    # ---- Strategy selection -----------------------------------------------
    if args.strategy == "all":
        strategies = [Strategy.RANDOM, Strategy.UNCERTAINTY, Strategy.CALIBRATION_AWARE]
    else:
        strategies = [Strategy(args.strategy)]

    # ---- Run AL loops -----------------------------------------------------
    results: Dict[str, dict] = {}
    for strategy in strategies:
        # Each strategy starts from the same initial labelled set
        run_rng = np.random.default_rng(args.seed + hash(strategy.value) % 1000)
        results[strategy.value] = run_al_loop(
            strategy=strategy,
            base_dataset=base_dataset,
            n_iterations=args.iterations,
            output_dir=args.output_dir,
            rng=run_rng,
            draws=args.draws,
            tune=args.tune,
        )

    # ---- Final calibration audit & curve ----------------------------------
    log.info("Generating calibration curve ...")
    calib_results = {
        s: r["final_calib"]
        for s, r in results.items()
    }
    plot_calibration_curve(
        results=calib_results,
        output_dir=args.output_dir,
        title=f"Calibration Curves — After {args.iterations} AL Iterations",
    )

    # ---- Strategy comparison bar chart ------------------------------------
    if len(results) > 1:
        log.info("Generating strategy comparison chart ...")
        final_metrics = {
            s: {
                "ece":     r["final_calib"].ece,
                "picp_90": r["final_calib"].picp_90,
                "rmse":    r["history"]["rmse"][-1],
            }
            for s, r in results.items()
        }
        plot_strategy_comparison(final_metrics, args.output_dir)

    # ---- Print calibration reports ----------------------------------------
    for s, r in results.items():
        print_calibration_report(r["final_calib"], label=s)

    # ---- Final summary table ----------------------------------------------
    print("\n" + "═" * 62)
    print("  FINAL SUMMARY")
    print("═" * 62)
    header = f"  {'Strategy':<22}  {'ECE':>8}  {'PICP90':>8}  {'RMSE':>8}"
    print(header)
    print("  " + "-" * 56)
    for s, r in results.items():
        ece    = r["final_calib"].ece
        picp   = r["final_calib"].picp_90
        r_rmse = r["history"]["rmse"][-1]
        print(f"  {s:<22}  {ece:>8.4f}  {picp:>8.4f}  {r_rmse:>8.4f}")
    print("═" * 62)

    # ---- List saved plots -------------------------------------------------
    saved = sorted(Path(args.output_dir).glob("*.png"))
    print(f"\n  {len(saved)} plots saved to: {Path(args.output_dir).resolve()}")
    for p in saved:
        print(f"    • {p.name}")
    print()


if __name__ == "__main__":
    main()
