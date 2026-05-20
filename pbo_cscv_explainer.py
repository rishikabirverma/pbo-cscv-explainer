"""
PBO via CSCV — a reference implementation and explainer.

This script implements the Combinatorially Symmetric Cross-Validation (CSCV)
estimator of the Probability of Backtest Overfitting (PBO), following:

    Bailey, D. H., Borwein, J., Lopez de Prado, M., & Zhu, Q. J. (2014).
    "The Probability of Backtest Overfitting".
    Journal of Computational Finance, 20(4), 39-69.

The core idea:
  - You evaluated N strategy variants on a single backtest period.
  - You picked the variant with the highest in-sample (IS) performance metric.
  - How likely is it that this "best" variant is just a lucky draw with no real
    edge, i.e. how likely is it to underperform the median out-of-sample (OOS)?
  - PBO answers that question by combinatorially splitting your time series
    into IS / OOS halves and counting how often the IS-best variant ends up in
    the bottom half OOS.

A PBO close to 0 means your selection process is statistically reliable.
A PBO close to 1 means your "best variant" is statistically indistinguishable
from a lucky draw on noise.

Run:
    python pbo_cscv_explainer.py
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Toy data generator
# ---------------------------------------------------------------------------

def generate_strategy_returns(
    n_strategies: int = 100,
    n_periods: int = 1000,
    n_strategies_with_edge: int = 0,
    edge_per_period: float = 0.0005,
    noise_sigma: float = 0.01,
    seed: int = 0,
) -> np.ndarray:
    """
    Returns an (n_periods, n_strategies) matrix of synthetic strategy returns.

    The first `n_strategies_with_edge` strategies have a real positive edge
    of `edge_per_period`. The remainder are pure Gaussian noise with sigma
    `noise_sigma`. Use `n_strategies_with_edge = 0` to simulate the worst-case
    "everything is noise" regime.
    """
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, noise_sigma, size=(n_periods, n_strategies))
    if n_strategies_with_edge > 0:
        returns[:, :n_strategies_with_edge] += edge_per_period
    return returns


def annualised_sharpe(returns: np.ndarray, periods_per_year: int = 252) -> np.ndarray:
    """Per-column annualised Sharpe ratio. Returns shape (n_strategies,)."""
    mu = returns.mean(axis=0)
    sd = returns.std(axis=0, ddof=1)
    sd = np.where(sd == 0.0, 1e-12, sd)
    return (mu / sd) * math.sqrt(periods_per_year)


# ---------------------------------------------------------------------------
# CSCV implementation
# ---------------------------------------------------------------------------

def cscv_pbo(
    returns: np.ndarray,
    n_blocks: int = 16,
    performance_fn=annualised_sharpe,
) -> dict:
    """
    Combinatorially Symmetric Cross-Validation estimator of PBO.

    Parameters
    ----------
    returns : np.ndarray
        Shape (n_periods, n_strategies). Per-period returns for each strategy
        variant evaluated on the same time series.
    n_blocks : int
        Number of equal-length blocks to slice the time series into. Bailey et
        al. recommend an even number between 8 and 16 for typical backtests.
    performance_fn : callable
        Maps a (n_periods, n_strategies) returns block to a (n_strategies,)
        performance vector. Defaults to annualised Sharpe.

    Returns
    -------
    dict with keys:
        'logits'    : array of logit(rank_oos / (N+1)) values, one per split
        'pbo'       : Probability of Backtest Overfitting (float in [0, 1])
        'splits'    : number of combinatorial splits used
        'n_strats'  : number of strategy variants
    """
    n_periods, n_strats = returns.shape
    assert n_blocks % 2 == 0, "n_blocks must be even (S/2 in / S/2 out)."
    assert n_periods >= n_blocks, "Need at least one period per block."

    block_size = n_periods // n_blocks
    # Truncate to a clean multiple of n_blocks
    returns = returns[: block_size * n_blocks]
    blocks = returns.reshape(n_blocks, block_size, n_strats)

    half = n_blocks // 2
    all_block_indices = list(range(n_blocks))

    logits = []
    for is_indices in combinations(all_block_indices, half):
        oos_indices = [i for i in all_block_indices if i not in is_indices]

        is_returns = blocks[list(is_indices)].reshape(-1, n_strats)
        oos_returns = blocks[oos_indices].reshape(-1, n_strats)

        is_perf = performance_fn(is_returns)
        oos_perf = performance_fn(oos_returns)

        is_best_idx = int(np.argmax(is_perf))
        oos_ranks = np.argsort(np.argsort(oos_perf))  # 0 = worst, N-1 = best
        oos_rank_of_is_best = int(oos_ranks[is_best_idx])

        # Relative rank in [1/(N+1), N/(N+1)], avoiding 0/1 in logit
        rel_rank = (oos_rank_of_is_best + 1) / (n_strats + 1)
        logit = math.log(rel_rank / (1.0 - rel_rank))
        logits.append(logit)

    logits = np.array(logits)
    # PBO = P(logit < 0) = probability the IS-best lands in the bottom half OOS
    pbo = float(np.mean(logits < 0.0))

    return {
        "logits": logits,
        "pbo": pbo,
        "splits": len(logits),
        "n_strats": n_strats,
    }


# ---------------------------------------------------------------------------
# Demonstrations
# ---------------------------------------------------------------------------

def demo_pure_noise():
    """
    Case 1: 100 strategies, all pure noise.
    Expectation: PBO close to 0.5 (the IS-best is essentially random OOS).
    """
    returns = generate_strategy_returns(
        n_strategies=100,
        n_periods=1000,
        n_strategies_with_edge=0,
        seed=42,
    )
    result = cscv_pbo(returns, n_blocks=16)
    print(f"[pure noise]  PBO = {result['pbo']:.3f}  "
          f"over {result['splits']} splits, {result['n_strats']} strategies")
    return result


def demo_real_edge():
    """
    Case 2: 100 strategies, 10 of which have a real edge.
    Expectation: PBO close to 0 (the IS-best is usually a real-edge strategy
    and ranks well OOS too).
    """
    returns = generate_strategy_returns(
        n_strategies=100,
        n_periods=1000,
        n_strategies_with_edge=10,
        edge_per_period=0.0008,
        seed=42,
    )
    result = cscv_pbo(returns, n_blocks=16)
    print(f"[real edge]   PBO = {result['pbo']:.3f}  "
          f"over {result['splits']} splits, {result['n_strats']} strategies")
    return result


def demo_overfit_search():
    """
    Case 3: 1000 strategies, all pure noise, large search.
    Expectation: PBO close to 0.5. Demonstrates that scaling up the variant
    search does not buy you statistical reliability if the underlying edge
    is zero. Argues against brute-force parameter sweeps without prior
    hypothesis discipline.
    """
    returns = generate_strategy_returns(
        n_strategies=1000,
        n_periods=1000,
        n_strategies_with_edge=0,
        seed=42,
    )
    result = cscv_pbo(returns, n_blocks=16)
    print(f"[wide search] PBO = {result['pbo']:.3f}  "
          f"over {result['splits']} splits, {result['n_strats']} strategies")
    return result


def plot_logit_distributions(results: dict[str, dict]):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4),
                             sharey=True)
    if len(results) == 1:
        axes = [axes]
    for ax, (label, res) in zip(axes, results.items()):
        ax.hist(res["logits"], bins=30, edgecolor="black", alpha=0.75)
        ax.axvline(0.0, color="red", linewidth=1.5,
                   label="logit = 0 (OOS median)")
        ax.set_title(f"{label}\nPBO = {res['pbo']:.3f}")
        ax.set_xlabel("logit( OOS rank of IS-best )")
        ax.set_ylabel("count")
        ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    out_path = "pbo_logit_distributions.png"
    plt.savefig(out_path, dpi=140)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    r1 = demo_pure_noise()
    r2 = demo_real_edge()
    r3 = demo_overfit_search()
    plot_logit_distributions({
        "Pure noise (N=100)": r1,
        "Real edge (10 / 100 strategies)": r2,
        "Pure noise (N=1000, wide search)": r3,
    })
