"""
visualization.py
----------------
All plotting routines for the Meta-Bayesian Active Learning project.

Each function is self-contained: it receives data, creates a figure,
saves it to `output_dir`, and returns the figure path.

Plot catalogue
~~~~~~~~~~~~~~
1. plot_regression       — posterior samples + uncertainty bands + data
2. plot_calibration_curve — nominal vs empirical coverage curve
3. plot_uncertainty_error  — scatter: predictive σ vs |error|
4. plot_active_learning_history — ECE / PICP / RMSE over AL iterations
5. plot_comparison        — side-by-side metric comparison across strategies
6. plot_acquisition_scores — acquisition score landscape per strategy
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend; safe for headless runs
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

from calibration import CalibrationResult

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

PALETTE = {
    "random":            "#7B8FA1",
    "uncertainty":       "#F4A261",
    "calibration_aware": "#2A9D8F",
    "data":              "#264653",
    "truth":             "#E9C46A",
    "band_90":           "#A8DADC",
    "band_50":           "#457B9D",
    "positive":          "#2A9D8F",
    "negative":          "#E76F51",
}

def _apply_style() -> None:
    plt.rcParams.update({
        "font.family":       "monospace",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.alpha":        0.3,
        "figure.dpi":        130,
        "axes.titlesize":    11,
        "axes.labelsize":    10,
    })


# ---------------------------------------------------------------------------
# 1. Regression plot
# ---------------------------------------------------------------------------

def plot_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    pred_stats: dict,
    posterior_samples: np.ndarray,
    output_dir: str,
    label: str = "",
    n_post_lines: int = 40,
) -> str:
    """
    Plot posterior regression lines, uncertainty bands, and training data.

    Parameters
    ----------
    pred_stats        : dict from model.predictive_statistics()
    posterior_samples : shape (S, len(X_test))
    n_post_lines      : How many individual posterior lines to draw.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(9, 5))

    # --- 90% and 50% credible bands ----------------------------------------
    ax.fill_between(
        X_test,
        pred_stats["ci_lower_90"],
        pred_stats["ci_upper_90"],
        alpha=0.25,
        color=PALETTE["band_90"],
        label="90% CI",
    )
    ax.fill_between(
        X_test,
        pred_stats["ci_lower_50"],
        pred_stats["ci_upper_50"],
        alpha=0.40,
        color=PALETTE["band_50"],
        label="50% CI",
    )

    # --- individual posterior lines ----------------------------------------
    indices = np.random.choice(posterior_samples.shape[0], size=n_post_lines, replace=False)
    for i in indices:
        ax.plot(X_test, posterior_samples[i], color=PALETTE["band_90"], alpha=0.08, lw=0.8)

    # --- posterior mean + truth --------------------------------------------
    ax.plot(X_test, pred_stats["mean"], color=PALETTE["band_50"], lw=2.0, label="Posterior mean")
    ax.plot(X_test, y_test, "--", color=PALETTE["truth"], lw=1.5, label="True function")

    # --- training data -------------------------------------------------
    ax.scatter(X_train, y_train, color=PALETTE["data"], s=40, zorder=5, label=f"Train (n={len(X_train)})")

    title = f"Bayesian Regression — Posterior Predictive"
    if label:
        title += f"  [{label}]"
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=8, loc="upper left")

    path = str(Path(output_dir) / f"regression_{label.replace(' ', '_')}.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 2. Calibration curve
# ---------------------------------------------------------------------------

def plot_calibration_curve(
    results: Dict[str, CalibrationResult],
    output_dir: str,
    title: str = "Calibration Curve",
) -> str:
    """
    Plot nominal vs empirical coverage for one or more strategies.
    The diagonal is perfect calibration.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(6, 6))

    # Perfect calibration diagonal
    diag = np.linspace(0, 1, 100)
    ax.plot(diag, diag, "k--", lw=1, alpha=0.5, label="Perfect calibration")

    strategy_colors = {
        "random":            PALETTE["random"],
        "uncertainty":       PALETTE["uncertainty"],
        "calibration_aware": PALETTE["calibration_aware"],
    }

    for name, result in results.items():
        color = strategy_colors.get(name, "gray")
        ax.plot(
            result.nominal_levels,
            result.empirical_coverage,
            "-o",
            color=color,
            markersize=4,
            lw=2,
            label=f"{name}  (ECE={result.ece:.3f})",
        )
        ax.fill_between(
            result.nominal_levels,
            result.nominal_levels,
            result.empirical_coverage,
            alpha=0.07,
            color=color,
        )

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Nominal coverage (α)")
    ax.set_ylabel("Empirical coverage")
    ax.set_title(title)
    ax.legend(fontsize=8)

    path = str(Path(output_dir) / "calibration_curve.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 3. Uncertainty vs error scatter
# ---------------------------------------------------------------------------

def plot_uncertainty_vs_error(
    predictive_std: np.ndarray,
    abs_errors: np.ndarray,
    output_dir: str,
    label: str = "",
) -> str:
    """
    Scatter plot: predictive σ on x-axis, |y_true − ŷ| on y-axis.

    A well-calibrated model shows a positive correlation — high uncertainty
    regions should also have high errors.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(predictive_std, abs_errors, alpha=0.4, s=12,
               color=PALETTE["calibration_aware"])

    # Reference line: y = 1.645 * σ (90% CI half-width for a Gaussian)
    x_line = np.linspace(predictive_std.min(), predictive_std.max(), 200)
    ax.plot(x_line, 1.645 * x_line, "--", color=PALETTE["negative"],
            lw=1.5, label="90% Gaussian reference")

    # Linear fit
    coef = np.polyfit(predictive_std, abs_errors, 1)
    ax.plot(x_line, np.polyval(coef, x_line), "-",
            color=PALETTE["data"], lw=1.5, label=f"Linear fit (slope={coef[0]:.2f})")

    correlation = float(np.corrcoef(predictive_std, abs_errors)[0, 1])
    ax.set_title(f"Predictive σ vs Absolute Error  [r={correlation:.3f}]"
                 + (f" — {label}" if label else ""))
    ax.set_xlabel("Predictive std (σ)")
    ax.set_ylabel("|y_true − ŷ|")
    ax.legend(fontsize=8)

    path = str(Path(output_dir) / f"uncertainty_vs_error_{label.replace(' ', '_')}.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 4. Active-learning history
# ---------------------------------------------------------------------------

def plot_al_history(
    history: Dict[str, List[float]],
    output_dir: str,
    strategy_name: str = "",
) -> str:
    """
    Plot ECE, PICP@90%, and RMSE over active-learning iterations.

    Parameters
    ----------
    history : dict with keys 'ece', 'picp_90', 'rmse' (each a list of floats).
    """
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    metrics = [
        ("ece",     "ECE",        PALETTE["negative"],          True),
        ("picp_90", "PICP @ 90%", PALETTE["calibration_aware"], False),
        ("rmse",    "RMSE",       PALETTE["uncertainty"],        True),
    ]

    iterations = np.arange(1, len(history["ece"]) + 1)

    for ax, (key, ylabel, color, lower_better) in zip(axes, metrics):
        vals = history[key]
        ax.plot(iterations, vals, "-o", color=color, lw=2, markersize=5)
        ax.fill_between(iterations, vals, alpha=0.15, color=color)
        if key == "picp_90":
            ax.axhline(0.90, ls="--", color="gray", lw=1, label="Ideal (0.90)")
            ax.legend(fontsize=8)
        ax.set_xlabel("AL Iteration")
        ax.set_ylabel(ylabel)
        title = f"{ylabel}  ({'lower ↓' if lower_better else 'closer to 0.90 ↑'})"
        if strategy_name:
            title = f"{strategy_name}\n{title}"
        ax.set_title(title)

    path = str(Path(output_dir) / f"al_history_{strategy_name.replace(' ', '_')}.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 5. Strategy comparison (bar charts)
# ---------------------------------------------------------------------------

def plot_strategy_comparison(
    final_metrics: Dict[str, Dict[str, float]],
    output_dir: str,
) -> str:
    """
    Bar chart comparing final ECE, PICP@90%, and RMSE across strategies.

    Parameters
    ----------
    final_metrics : {strategy_name: {metric_name: value}}
    """
    _apply_style()
    strategies = list(final_metrics.keys())
    metrics    = ["ece", "picp_90", "rmse"]
    labels     = ["ECE ↓", "PICP@90% (→0.9)", "RMSE ↓"]
    colors     = [PALETTE.get(s, "gray") for s in strategies]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    for ax, metric, label in zip(axes, metrics, labels):
        values = [final_metrics[s].get(metric, 0.0) for s in strategies]
        bars = ax.bar(strategies, values, color=colors, alpha=0.85, edgecolor="white", width=0.5)

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.02,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

        if metric == "picp_90":
            ax.axhline(0.90, ls="--", color="gray", lw=1.2)
        ax.set_title(label)
        ax.set_ylabel(label.split(" ")[0])
        ax.set_xticklabels(strategies, rotation=12, ha="right")

    fig.suptitle("Strategy Comparison — Final AL Checkpoint", fontweight="bold", fontsize=12)
    path = str(Path(output_dir) / "strategy_comparison.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 6. Acquisition score landscape
# ---------------------------------------------------------------------------

def plot_acquisition_scores(
    X_query: np.ndarray,
    score_dict: Dict[str, np.ndarray],
    X_selected: Dict[str, float],
    output_dir: str,
    iteration: int = 0,
) -> str:
    """
    Overlay acquisition score curves for all strategies on a single plot.

    Parameters
    ----------
    score_dict  : {strategy_name: scores_array}  (all on same X_query grid)
    X_selected  : {strategy_name: x_value_chosen}
    iteration   : current AL iteration (for filename uniqueness)
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(9, 4))

    strategy_colors = {
        "random":            PALETTE["random"],
        "uncertainty":       PALETTE["uncertainty"],
        "calibration_aware": PALETTE["calibration_aware"],
    }

    for name, scores in score_dict.items():
        color = strategy_colors.get(name, "gray")
        norm_scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
        ax.plot(X_query, norm_scores, lw=1.8, color=color, alpha=0.85, label=name)
        if name in X_selected:
            ax.axvline(X_selected[name], color=color, lw=1.2, ls="--", alpha=0.6)

    ax.set_title(f"Normalised Acquisition Scores — Iteration {iteration}")
    ax.set_xlabel("x"); ax.set_ylabel("Score (normalised)")
    ax.legend(fontsize=8)

    path = str(Path(output_dir) / f"acquisition_scores_iter{iteration:02d}.png")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
