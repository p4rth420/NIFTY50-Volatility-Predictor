"""Forecast combinations and a Model Confidence Set over every saved model.

    python -m volpredictor.compare [--reports reports] [--out reports/compare]

Reads the saved out-of-sample forecasts from reports/volatility (VIX + events models) and
reports/volatility_vix (VIX-only models), so nothing is refit. Adds two equal-weight
combinations, averaged in log variance (a geometric mean of the variance forecasts):

    Combo-X   = mean(HAR-X, LightGBM-X, LSTM-X)
    Combo-VIX = mean(HAR-VIX, LightGBM-VIX, LSTM-VIX)

Then scores every model on the common sample and runs the Model Confidence Set for
squared error (log variance) and QLIKE, on raw forecasts and on calibrated ones.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate import calibrate
from .data import download_ohlc
from .evaluate import (change_diagnostics, diebold_mariano, mincer_zarnowitz, oos_r2, qlike,
                       rmse, squared_error)
from .features import build_dataset
from .mcs import model_confidence_set

COMBOS = {
    "Combo-X": ["HAR-X", "LightGBM-X", "LSTM-X"],
    "Combo-VIX": ["HAR-VIX", "LightGBM-VIX", "LSTM-VIX"],
}
BENCHES = ["HAR-RV", "HAR-VIX", "HAR-X"]


def load_forecasts(reports: Path) -> pd.DataFrame:
    a = pd.read_csv(reports / "volatility" / "forecasts_log_variance.csv", index_col=0,
                    parse_dates=True)
    b = pd.read_csv(reports / "volatility_vix" / "forecasts_log_variance.csv", index_col=0,
                    parse_dates=True)
    fc = a.join(b[[c for c in b.columns if c.endswith("-VIX")]])
    for name, parts in COMBOS.items():
        fc[name] = fc[parts].mean(axis=1)
    return fc


def loss_frames(fc: pd.DataFrame, var: pd.DataFrame, names: list[str]):
    y = fc["actual"].to_numpy()
    rv = np.exp(y)
    se = pd.DataFrame({n: squared_error(y, fc[n]) for n in names}, index=fc.index)
    ql = pd.DataFrame({n: qlike(rv, var[n].to_numpy()) for n in names}, index=fc.index)
    return se, ql


def accuracy_table(fc, var, names, ds):
    y = fc["actual"].to_numpy()
    rv = np.exp(y)
    lw = ds["log_rv_w"].reindex(fc.index)
    lm = ds["log_rv_m"].reindex(fc.index)
    rows = {}
    for n in names:
        mz = mincer_zarnowitz(y, fc[n])
        ch = change_diagnostics(y, fc[n], lw, lm)
        rows[n] = {"RMSE": rmse(y, fc[n]), "QLIKE": float(np.mean(qlike(rv, var[n]))),
                   "R2_log": oos_r2(y, fc[n]), "MZ_a": mz.a, "MZ_b": mz.b, "MZ_p": mz.pvalue,
                   "spike_hit_from_normal": ch["spike_hit_from_normal"]}
    return pd.DataFrame(rows).T


def dm_table(se, ql, names, benches):
    rows = []
    for bench in benches:
        for n in names:
            if n == bench:
                continue
            r1 = diebold_mariano(se[n], se[bench])
            r2 = diebold_mariano(ql[n], ql[bench])
            rows.append({"model": n, "vs": bench, "DM_mse": r1.stat, "p_mse": r1.pvalue,
                         "DM_qlike": r2.stat, "p_qlike": r2.pvalue})
    return pd.DataFrame(rows)


def mcs_table(se, ql, alpha, block, reps):
    out = {}
    for label, L in [("squared_error", se), ("qlike", ql)]:
        r = model_confidence_set(L, alpha=alpha, block=block, reps=reps)
        out[f"p_{label}"] = r.pvalues
        out[f"in_{int(100 * (1 - alpha))}pct_{label}"] = r.pvalues >= alpha
        out[f"rank_{label}"] = pd.Series({n: len(r.elimination) - i
                                          for i, n in enumerate(r.elimination)})
    return pd.DataFrame(out)


def run(args):
    reports, out = Path(args.reports), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = build_dataset(download_ohlc())
    fc_all = load_forecasts(reports)
    names = [c for c in fc_all.columns if c != "actual"]
    fc_all.to_csv(out / "forecasts_with_combos.csv")
    pd.set_option("display.width", 220)
    results = {}

    for version in ["raw", "calibrated"]:
        if version == "raw":
            fc = fc_all.dropna()
            var = np.exp(fc[names])
        else:
            cal_log, cal_var, _ = calibrate(fc_all, names, horizon=5, window=args.calibrate_window)
            keep = cal_log.dropna().index
            fc, var = cal_log.loc[keep], cal_var.loc[keep]
        se, ql = loss_frames(fc, var, names)
        acc = accuracy_table(fc, var, names, ds)
        dm = dm_table(se, ql, names, BENCHES)
        mcs = mcs_table(se, ql, args.alpha, args.block, args.reps)
        sens = {}
        for blk in args.sensitivity_blocks:
            r_se = model_confidence_set(se, args.alpha, blk, args.reps)
            r_ql = model_confidence_set(ql, args.alpha, blk, args.reps)
            sens[f"block {blk}"] = {"squared_error": ", ".join(r_se.included),
                                    "qlike": ", ".join(r_ql.included)}
        sens = pd.DataFrame(sens).T

        acc.to_csv(out / f"accuracy_{version}.csv")
        dm.to_csv(out / f"diebold_mariano_{version}.csv", index=False)
        mcs.to_csv(out / f"mcs_{version}.csv")
        sens.to_csv(out / f"mcs_block_sensitivity_{version}.csv")
        results[version] = dict(acc=acc, dm=dm, mcs=mcs, sens=sens)

        span = f"{fc.index[0].date()} to {fc.index[-1].date()}, {len(fc)} forecasts"
        print(f"\n######## {version.upper()} forecasts ({span}) ########")
        print("\n=== Accuracy (sorted by QLIKE) ===")
        print(acc.sort_values("QLIKE").to_string(float_format=lambda v: f"{v:.3f}"))
        print(f"\n=== Model Confidence Set, alpha {args.alpha}, block {args.block}, "
              f"{args.reps} bootstrap reps (p >= {args.alpha} = in the set) ===")
        print(mcs.sort_values("p_qlike", ascending=False)
                 .to_string(float_format=lambda v: f"{v:.3f}"))
        print("\n=== Combinations vs benchmarks (Diebold-Mariano; negative = combo better) ===")
        print(dm[dm.model.isin(COMBOS)].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"\n=== {int(100 * (1 - args.alpha))}% MCS by bootstrap block length ===")
        print(sens.to_string())
    print(f"\nCSVs written to {out.resolve()}")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m volpredictor.compare")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--out", default="reports/compare")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--sensitivity-blocks", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--calibrate-window", type=int, default=504)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
