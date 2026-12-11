"""Forecast losses (RMSE, QLIKE) and the Diebold-Mariano test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def squared_error(y_log, yhat_log):
    """Squared error on the log-variance scale (the scale the models are trained on)."""
    return (np.asarray(y_log) - np.asarray(yhat_log)) ** 2


def qlike(rv, h):
    """QLIKE loss per observation, on the variance level: rv/h - log(rv/h) - 1.

    Zero when the forecast h equals realised variance rv; penalises
    under-prediction more than over-prediction. Robust to noise in the RV proxy
    (Patton 2011).
    """
    ratio = np.asarray(rv) / np.asarray(h)
    return ratio - np.log(ratio) - 1.0


def rmse(y_log, yhat_log) -> float:
    return float(np.sqrt(np.mean(squared_error(y_log, yhat_log))))


def mean_qlike(y_log, yhat_log) -> float:
    return float(np.mean(qlike(np.exp(y_log), np.exp(yhat_log))))


def oos_r2(y_log, yhat_log) -> float:
    """Out-of-sample R^2 on log variance (1 - SSE / SST around the test mean)."""
    y = np.asarray(y_log)
    return float(1.0 - np.sum((y - yhat_log) ** 2) / np.sum((y - y.mean()) ** 2))


def _nw_lags(T: int, horizon: int) -> int:
    """At least horizon-1 (overlapping targets) and the Newey-West rule 4*(T/100)^(2/9)."""
    return max(horizon - 1, int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0))))


@dataclass
class MZResult:
    a: float
    b: float
    se_a: float
    se_b: float
    r2: float
    wald: float
    pvalue: float
    n: int


def mincer_zarnowitz(y, yhat, horizon: int = 5, lags: int | None = None) -> MZResult:
    """Mincer-Zarnowitz regression y = a + b*yhat + e, by OLS.

    An unbiased, efficient forecast has a = 0 and b = 1. b < 1 means the forecast moves
    too much (it over-reacts); b > 1 means it moves too little. Standard errors and the
    joint Wald test of (a, b) = (0, 1) use a Newey-West covariance, because 5-day
    targets overlap and the errors are autocorrelated. The Wald statistic is chi-squared
    with 2 degrees of freedom.
    """
    y = np.asarray(y, float)
    f = np.asarray(yhat, float)
    ok = np.isfinite(y) & np.isfinite(f)
    y, f = y[ok], f[ok]
    T = len(y)
    if lags is None:
        lags = _nw_lags(T, horizon)
    X = np.column_stack([np.ones(T), f])
    Q_inv = np.linalg.inv(X.T @ X)
    beta = Q_inv @ X.T @ y
    e = y - X @ beta
    g = X * e[:, None]
    omega = g.T @ g
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        G = g[k:].T @ g[:-k]
        omega += w * (G + G.T)
    V = Q_inv @ omega @ Q_inv
    diff = beta - np.array([0.0, 1.0])
    wald = float(diff @ np.linalg.solve(V, diff))
    r2 = float(1.0 - e @ e / np.sum((y - y.mean()) ** 2))
    return MZResult(float(beta[0]), float(beta[1]), float(np.sqrt(V[0, 0])),
                    float(np.sqrt(V[1, 1])), r2, wald, float(stats.chi2.sf(wald, 2)), T)


@dataclass
class DMResult:
    stat: float
    pvalue: float
    mean_diff: float
    n: int
    lags: int


def diebold_mariano(loss_model, loss_bench, horizon: int = 5, lags: int | None = None) -> DMResult:
    """Diebold-Mariano test of equal predictive accuracy, with the Harvey-Leybourne-Newbold
    small-sample correction.

    d_t = loss_model_t - loss_bench_t. A negative statistic means the model has the lower
    loss (beats the benchmark). The long-run variance of d uses a Newey-West (Bartlett)
    estimator, so it stays positive; the lag is at least horizon-1, because 5-day-ahead
    targets overlap and d_t is at least MA(4), and at least the Newey-West rule of thumb
    4*(T/100)^(2/9), because volatility forecast errors are persistent.
    p-values are two-sided, from Student-t with T-1 degrees of freedom.
    """
    d = np.asarray(loss_model, float) - np.asarray(loss_bench, float)
    d = d[np.isfinite(d)]
    T = len(d)
    if lags is None:
        lags = _nw_lags(T, horizon)
    dbar = d.mean()
    u = d - dbar
    lrv = u @ u / T
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        lrv += 2.0 * w * (u[k:] @ u[:-k]) / T
    if lrv <= 0:
        return DMResult(np.nan, np.nan, float(dbar), T, lags)
    dm = dbar / np.sqrt(lrv / T)
    h = horizon
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = float(dm * hln)
    pvalue = float(2.0 * stats.t.sf(abs(stat), df=T - 1))
    return DMResult(stat, pvalue, float(dbar), T, lags)


def change_diagnostics(y, yhat, last_week, month, big: float = 0.5) -> dict:
    """Does the forecast anticipate next week's CHANGE, or only echo last week?

    Changes are measured from last week's realised log variance (`last_week`, the naive
    forecast). A "spike" is a rise of more than `big` in log variance (~65% in variance).
    Spikes are split by where they start: from a calm week (last week below the 22-day
    average, so a rise is partly just mean reversion) or from a normal/high week (a
    genuine shock). Only the second is real anticipation.
    """
    y, f = np.asarray(y, float), np.asarray(yhat, float)
    lw, m = np.asarray(last_week, float), np.asarray(month, float)
    dy, dp = y - lw, f - lw
    calm = lw < m
    up = dy > big
    shock = up & ~calm
    return {
        "R2_change": float(1 - np.sum((dy - dp) ** 2) / np.sum((dy - dy.mean()) ** 2)),
        "direction_hit": float(np.mean(np.sign(dp) == np.sign(dy))),
        "spike_hit_from_calm": float(np.mean(dp[up & calm] > 0)),
        "spike_hit_from_normal": float(np.mean(dp[shock] > 0)),
        "share_of_spike_predicted": float(np.median(dp[up] / dy[up])),
        "n_spikes_calm": int(np.sum(up & calm)),
        "n_spikes_normal": int(np.sum(shock)),
    }
