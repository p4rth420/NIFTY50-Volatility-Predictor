"""Turn each model's volatility forecast into a volatility-targeting Nifty 50 strategy.

At the close of day t the strategy holds w_t = min(target_vol / sigma_hat_t, max_leverage)
of the index for the next day, where sigma_hat_t = sqrt(252 * k * exp(yhat_t)) is the model's
annualised forecast of next week's volatility. k = mean(squared close-to-close return) /
mean(GK variance) over the training period only: it puts the intraday GK forecast on the
close-to-close scale the strategy actually earns, without looking ahead. The position is
rebalanced daily and pays `cost_bps` per unit of turnover. Cash (or borrowing above 1x) earns/pays `rf`.

A better volatility forecast should show up as a higher Sharpe ratio and a shallower
drawdown: exposure is cut before turbulent weeks and raised in calm ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = 252


def vol_target_weights(yhat_log: pd.Series, target_vol: float = 0.15,
                       max_leverage: float = 2.0, scale: float = 1.0) -> pd.Series:
    """`scale` converts GK variance to close-to-close variance (GK misses overnight gaps)."""
    sigma = np.sqrt(PERIODS * scale * np.exp(yhat_log))
    return (target_vol / sigma).clip(upper=max_leverage)


def strategy_returns(weights: pd.Series, next_ret: pd.Series, cost_bps: float = 2.0,
                     rf: float = 0.0) -> pd.Series:
    """Daily simple returns of holding `weights[t]` from close t to close t+1."""
    rf_d = rf / PERIODS
    turnover = weights.diff().abs().fillna(weights.abs())
    return rf_d + weights * (next_ret - rf_d) - turnover * cost_bps / 1e4


def gk_to_close_scale(ret_d: pd.Series, gk: pd.Series) -> float:
    """Ratio of close-to-close to Garman-Klass variance on the rows given."""
    return float(np.mean(ret_d**2) / np.mean(gk))


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns).cumprod()
    return float((wealth / wealth.cummax() - 1.0).min())


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1.0 + returns).cumprod()
    return wealth / wealth.cummax() - 1.0


def performance(returns: pd.Series, rf: float = 0.0, weights: pd.Series | None = None) -> dict:
    excess = returns - rf / PERIODS
    years = len(returns) / PERIODS
    wealth = float((1.0 + returns).prod())
    mdd = max_drawdown(returns)
    cagr = wealth ** (1.0 / years) - 1.0
    out = {
        "Sharpe": float(excess.mean() / excess.std(ddof=1) * np.sqrt(PERIODS)),
        "MaxDrawdown": mdd,
        "CAGR": cagr,
        "AnnVol": float(returns.std(ddof=1) * np.sqrt(PERIODS)),
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
    }
    if weights is not None:
        out["AvgLeverage"] = float(weights.mean())
    return out
