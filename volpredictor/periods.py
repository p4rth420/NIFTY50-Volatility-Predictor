"""Score the out-of-sample forecasts separately in consecutive N-year windows.

Forecasts are not refit: each one was already made with data up to its own date only, so
slicing them by calendar window gives a clean per-period comparison, and keeps one
extreme episode (COVID, March 2020) from dominating the whole-sample numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import backtest as bt
from .evaluate import diebold_mariano, mincer_zarnowitz, qlike, rmse, squared_error


def period_labels(index: pd.DatetimeIndex, years: int) -> pd.Series:
    """Label each date with its window: '2016-2017', '2018-2019', ...; a short tail
    window is labelled by the years it actually covers."""
    first = index.year.min()
    start = first + ((index.year - first) // years) * years
    present = pd.Series(index.year, index=index).groupby(start).agg(["min", "max"])
    names = {s: (f"{lo}" if lo == hi else f"{lo}-{hi}") for s, (lo, hi) in present.iterrows()}
    return pd.Series([names[s] for s in start], index=index, name="period")


def evaluate_periods(ev: pd.DataFrame, strat: dict, names: list[str], years: int = 2,
                     horizon: int = 5, rf: float = 0.0, bench: str = "HAR-RV",
                     var: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (period, model) with accuracy, Mincer-Zarnowitz, DM vs `bench`, backtest.

    `var` holds the variance forecasts used for QLIKE (default: exp of the log forecasts).
    """
    if var is None:
        var = np.exp(ev[names])
    labels = period_labels(ev.index, years)
    rows = []
    for period, idx in ev.groupby(labels, sort=False).groups.items():
        sub = ev.loc[idx]
        y = sub["actual"].to_numpy()
        yb = sub[bench].to_numpy()
        rv = np.exp(y)
        vb = var.loc[idx, bench].to_numpy()
        for n in names + ["Buy & hold"]:
            row = {"period": period, "model": n, "n": len(sub)}
            if n in sub:
                f = sub[n].to_numpy()
                mz = mincer_zarnowitz(y, f, horizon=horizon)
                v = var.loc[idx, n].to_numpy()
                row.update(RMSE=rmse(y, f), QLIKE=float(np.mean(qlike(rv, v))),
                           MZ_a=mz.a, MZ_b=mz.b,
                           MZ_p=mz.pvalue, avg_miss=float(np.mean(y - f)))
                if n != bench:
                    dm_se = diebold_mariano(squared_error(y, f), squared_error(y, yb), horizon)
                    dm_ql = diebold_mariano(qlike(rv, v), qlike(rv, vb), horizon)
                    row.update(DM_mse=dm_se.stat, DM_mse_p=dm_se.pvalue,
                               DM_qlike=dm_ql.stat, DM_qlike_p=dm_ql.pvalue)
            r = strat[n].loc[idx]
            perf = bt.performance(r, rf)
            row.update(Sharpe=perf["Sharpe"], MaxDrawdown=perf["MaxDrawdown"])
            rows.append(row)
    return pd.DataFrame(rows)


def _dm_cell(stat, p):
    if pd.isna(stat):
        return "-"
    star = "**" if p < 0.01 else "*" if p < 0.05 else ""
    return f"{stat:+.2f}{star}"


def format_period_tables(tab: pd.DataFrame, bench: str = "HAR-RV") -> str:
    """Period-by-model grids, one per metric, as plain text."""
    order = list(dict.fromkeys(tab["model"]))
    periods = list(dict.fromkeys(tab["period"]))
    models = [m for m in order if m != "Buy & hold"]

    def grid(col, fmt, which=models):
        g = tab.pivot(index="period", columns="model", values=col).loc[periods, which]
        return g.to_string(float_format=fmt)

    def dm_grid(stat, p):
        t = tab[tab["model"].isin([m for m in models if m != bench])].copy()
        t["cell"] = [_dm_cell(s, q) for s, q in zip(t[stat], t[p])]
        return t.pivot(index="period", columns="model", values="cell").loc[periods].to_string()

    f4 = lambda v: f"{v:.4f}"  # noqa: E731
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    n = tab.groupby("period", sort=False)["n"].first()
    out = [
        "Forecasts per period: " + ", ".join(f"{p} {k}" for p, k in n.items()),
        "\n-- RMSE (log variance) --", grid("RMSE", f4),
        "\n-- QLIKE --", grid("QLIKE", f4),
        f"\n-- Diebold-Mariano vs {bench}, MSE loss (negative = beats {bench}; "
        "* p<0.05, ** p<0.01) --", dm_grid("DM_mse", "DM_mse_p"),
        f"\n-- Diebold-Mariano vs {bench}, QLIKE loss --", dm_grid("DM_qlike", "DM_qlike_p"),
        "\n-- Mincer-Zarnowitz b (ideal 1) --", grid("MZ_b", f3),
        "\n-- Mincer-Zarnowitz a (ideal 0) --", grid("MZ_a", f3),
        "\n-- Average miss, realised - forecast, log variance (ideal 0; negative = "
        "forecast too high) --", grid("avg_miss", f3),
        "\n-- Mincer-Zarnowitz joint test a=0, b=1: p-value --", grid("MZ_p", f3),
        "\n-- Sharpe ratio of the vol-targeting strategy --", grid("Sharpe", f3, order),
        "\n-- Max drawdown within the period --", grid("MaxDrawdown", pct, order),
    ]
    return "\n".join(out)
