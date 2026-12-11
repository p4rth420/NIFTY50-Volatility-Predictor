"""Out-of-sample recalibration of log-variance forecasts.

Two steps, applied to every model alike, each using only information available on the
forecast date:

1. Bias fix. Add the average forecast error (realised - forecast, in log variance) over
   the last `window` trading days whose 5-day targets have already closed (rows s with
   s + horizon <= t). This removes a level bias, such as a model trained mostly on
   turbulent years forecasting too high in calm ones.

2. Variance conversion. A forecast of log variance, turned back with exp(), lands below
   the mean variance (Jensen's inequality), and QLIKE punishes forecasts that are too low.
   The variance forecast is exp(f + s^2 / 2), where s^2 is the variance of the same past
   errors: the log-normal mean.

Without calibration the variance forecast is simply exp(f).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def error_stats(forecast: pd.Series, actual: pd.Series, horizon: int = 5, window: int = 504,
                min_obs: int = 126) -> tuple[pd.Series, pd.Series]:
    """Mean and variance of past forecast errors available at each date.

    At row t only errors from rows s <= t - horizon are used: their targets have closed.
    Rows with fewer than `min_obs` such errors get NaN.
    """
    err = (actual - forecast).to_numpy(dtype=float)
    mu = np.full(len(err), np.nan)
    var = np.full(len(err), np.nan)
    for t in range(len(err)):
        hi = t - horizon + 1
        if hi <= 0:
            continue
        e = err[max(0, hi - window) : hi]
        e = e[np.isfinite(e)]
        if len(e) >= min_obs:
            mu[t], var[t] = e.mean(), e.var()
    return pd.Series(mu, forecast.index), pd.Series(var, forecast.index)


def calibrate(fc: pd.DataFrame, names: list[str], horizon: int = 5, window: int = 504,
              min_obs: int = 126) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Calibrate every model column of `fc` (which also holds `actual`).

    Returns (log forecasts after the bias fix, variance forecasts, latest (mu, s2) per
    model). The latest values calibrate a live forecast made after the last row.
    """
    log_fc = fc[["actual"]].copy()
    var_fc = pd.DataFrame(index=fc.index)
    latest = {}
    for n in names:
        mu, s2 = error_stats(fc[n], fc["actual"], horizon, window, min_obs)
        log_fc[n] = fc[n] + mu
        var_fc[n] = np.exp(log_fc[n] + s2 / 2.0)
        latest[n] = (float(mu.iloc[-1]), float(s2.iloc[-1]))
    return log_fc, var_fc, latest


def plain_variance(fc: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Variance forecasts without calibration: exp(log forecast)."""
    return np.exp(fc[names])
