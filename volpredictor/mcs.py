"""Model Confidence Set (Hansen, Lunde and Nason, 2011, Econometrica).

Starting from all models, the procedure repeatedly tests "every model left is equally
good" and, while that is rejected, drops the worst one. The models still standing form
the set that contains the best model with confidence 1 - alpha. Every model also gets an
MCS p-value: it is in the (1 - alpha) set when its p-value is at least alpha.

Test statistic: T_max = max_i t_i, where t_i = d_i / se(d_i) and d_i is model i's average
loss minus the average loss across the models still in the set. Standard errors and the
null distribution come from a moving-block bootstrap, which keeps the autocorrelation of
the loss differences (5-day targets overlap, and volatility errors are persistent).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MCSResult:
    pvalues: pd.Series         # MCS p-value per model
    elimination: list[str]     # models in the order they were dropped, best model last
    included: list[str]        # models in the (1 - alpha) confidence set
    alpha: float
    block: int
    reps: int


def block_bootstrap_indices(T: int, block: int, reps: int, seed: int = 0) -> np.ndarray:
    """reps x T array of row indices from a circular moving-block bootstrap."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=(reps, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % T
    return idx.reshape(reps, -1)[:, :T]


def model_confidence_set(losses: pd.DataFrame, alpha: float = 0.10, block: int = 20,
                         reps: int = 5000, seed: int = 0) -> MCSResult:
    """Run the MCS on a T x M frame of per-period losses (lower is better)."""
    L = losses.to_numpy(dtype=float)
    names = list(losses.columns)
    T, M = L.shape
    idx = block_bootstrap_indices(T, block, reps, seed)
    # bootstrap means of every model's loss: reps x M (computed once, reused each round)
    boot = np.stack([L[idx[b]].mean(axis=0) for b in range(reps)])
    mean = L.mean(axis=0)

    alive = list(range(M))
    pvals = {}
    running = 0.0
    order = []
    while len(alive) > 1:
        m = mean[alive]
        bm = boot[:, alive]
        d = m - m.mean()                                    # d_i.
        dstar = bm - bm.mean(axis=1, keepdims=True)         # bootstrap d_i.
        se = np.sqrt(np.mean((dstar - d) ** 2, axis=0))
        t = d / se
        t_max = t.max()
        t_star = ((dstar - d) / se).max(axis=1)
        p = float(np.mean(t_star >= t_max))
        running = max(running, p)
        worst = alive[int(np.argmax(t))]
        pvals[names[worst]] = running
        order.append(names[worst])
        alive.remove(worst)
    pvals[names[alive[0]]] = 1.0
    order.append(names[alive[0]])
    pv = pd.Series(pvals)[names]
    return MCSResult(pv, order, [n for n in names if pv[n] >= alpha], alpha, block, reps)
