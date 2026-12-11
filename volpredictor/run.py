"""End-to-end run: data -> walk-forward forecasts -> losses, DM tests, backtest, plots."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt
from .calibrate import calibrate, plain_variance
from .data import TICKER, download_ohlc, download_vix
from .evaluate import (change_diagnostics, diebold_mariano, mincer_zarnowitz,
                       oos_r2, qlike, rmse, squared_error)
from .features import add_exogenous, build_dataset, load_events
from .models import GARCH, HAR, LSTM, LightGBM, Naive, live_forecast, walk_forward
from .periods import evaluate_periods, format_period_tables, period_labels

BENCH = "HAR-RV"
ALL_MODELS = ["naive", "har", "garch", "lightgbm", "lstm", "har-x", "lightgbm-x", "lstm-x"]
# Each X model and the base model it extends (for the X-vs-base Diebold-Mariano test).
X_BASE = {"HAR-X": "HAR-RV", "LightGBM-X": "LightGBM", "LSTM-X": "LSTM"}
# Categorical slots 1-5 of the reference palette, in fixed order; buy & hold is neutral gray.
COLORS = {"Naive": "#257de0", "HAR-RV": "#f47230", "GARCH": "#00b894",
          "LightGBM": "#f2a600", "LSTM": "#ee7fac", "HAR-X": "#008a17",
          "LightGBM-X": "#6a4ce2", "LSTM-X": "#ec4647", "Buy & hold": "#8c8c8c"}


# Which extra inputs the X models get, and the suffix that names them.
X_INPUTS = {"all": "-X", "vix": "-VIX", "events": "-EV"}


def x_name(generic: str, suffix: str) -> str:
    """'HAR-X' -> 'HAR-VIX' etc."""
    return generic[: -len("-X")] + suffix


def color(name: str) -> str:
    """X variants share their slot's colour whatever their inputs (HAR-VIX = HAR-X)."""
    for suffix in X_INPUTS.values():
        if name.endswith(suffix):
            name = name[: -len(suffix)] + "-X"
            break
    return COLORS.get(name, "#257de0")


def make_models(names, horizon, quick, xcols=(), suffix="-X"):
    out = []
    epochs = 15 if quick else 60
    for n in names:
        if n == "naive":
            out.append(Naive())
        elif n == "har":
            out.append(HAR())
        elif n == "garch":
            out.append(GARCH(horizon=horizon))
        elif n == "lightgbm":
            out.append(LightGBM())
        elif n == "lstm":
            out.append(LSTM(horizon=horizon, epochs=epochs))
        elif n == "har-x":
            out.append(HAR(extra=xcols, name=f"HAR{suffix}"))
        elif n == "lightgbm-x":
            out.append(LightGBM(extra=xcols, name=f"LightGBM{suffix}"))
        elif n == "lstm-x":
            out.append(LSTM(horizon=horizon, epochs=epochs, extra=xcols, name=f"LSTM{suffix}"))
        else:
            raise ValueError(f"unknown model {n!r}")
    return out


def run(args) -> dict:
    log = print
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"Downloading {args.ticker} daily OHLC from {args.start} ...")
    ohlc = download_ohlc(args.ticker, start=args.start, end=args.end, refresh=args.refresh)
    ds = build_dataset(ohlc, horizon=args.horizon)
    vix = download_vix(start=args.start, end=args.end, refresh=args.refresh)
    ds, xcols = add_exogenous(ds, vix, load_events(), args.horizon)
    if args.x_inputs == "vix":
        xcols = [c for c in xcols if not c.startswith("ev_")]
    elif args.x_inputs == "events":
        xcols = [c for c in xcols if c.startswith("ev_")]
    suffix = X_INPUTS[args.x_inputs]
    log(f"  India VIX from {vix.index[0].date()}; X-model inputs: {', '.join(xcols)}")
    log(f"  {len(ohlc)} trading days, {ohlc.index[0].date()} to {ohlc.index[-1].date()}; "
        f"dataset rows {len(ds)}; test period from {args.test_start}")

    # ---- walk-forward forecasts -------------------------------------------------------
    fc_path = out_dir / "forecasts_log_variance.csv"
    live = {}
    if args.from_forecasts:
        src = Path(args.forecasts_dir or out_dir)
        log(f"Reusing saved forecasts from {src} (no refit)")
        fc = pd.read_csv(src / "forecasts_log_variance.csv", index_col=0, parse_dates=True)
        names = [c for c in fc.columns if c != "actual"]
        if (src / "next_week_forecast.csv").exists():
            live = pd.read_csv(src / "next_week_forecast.csv", index_col=0)["log_var_5d"].to_dict()
        if src.resolve() != out_dir.resolve():
            fc.to_csv(fc_path)
        suffix = next((sf for sf in X_INPUTS.values() for c in names
                       if c.startswith("HAR") and c.endswith(sf)), suffix)
    else:
        models = make_models(args.models, args.horizon, args.quick, xcols, suffix)
        names = [m.name for m in models]
        preds = {}
        for m in models:
            t0 = time.time()
            every = args.lstm_refit_every if m.name.startswith("LSTM") else args.refit_every
            log(f"Walk-forward {m.name} (refit every {every} days) ...")
            preds[m.name] = walk_forward(m, ds, args.test_start, every, args.horizon, log=log)
            live[m.name] = live_forecast(m, ds, args.horizon)
            log(f"  done in {time.time() - t0:.1f}s")
        fc = pd.DataFrame(preds)
        fc.insert(0, "actual", ds["y"].reindex(fc.index))
        fc.to_csv(fc_path)
    if BENCH not in names:
        raise SystemExit("HAR-RV must be included: it is the Diebold-Mariano benchmark")

    # ---- optional recalibration -------------------------------------------------------
    # fc holds log-variance forecasts, vf the matching variance forecasts. Squared error,
    # Mincer-Zarnowitz and the change tests use fc; QLIKE, the backtest and charts use vf.
    latest = None
    if args.calibrate:
        fc, vf, latest = calibrate(fc, names, args.horizon, args.calibrate_window)
        fc.to_csv(out_dir / "forecasts_calibrated_log_variance.csv")
        vf.to_csv(out_dir / "forecasts_calibrated_variance.csv")
        log(f"Calibrated: bias fix from the last {args.calibrate_window} days of closed "
            "forecast errors, variance = exp(f + s2/2)")
    else:
        vf = plain_variance(fc, names)

    # ---- forecast accuracy on the common out-of-sample period --------------------------
    ev = fc.dropna()
    vev = vf.reindex(ev.index)
    y = ev["actual"].to_numpy()
    rv = np.exp(y)
    metrics = pd.DataFrame({
        n: {"RMSE": rmse(y, ev[n]), "QLIKE": float(np.mean(qlike(rv, vev[n]))),
            "R2_log": oos_r2(y, ev[n])}
        for n in names
    }).T
    metrics["RMSE_vs_HAR"] = metrics["RMSE"] / metrics.loc[BENCH, "RMSE"]
    metrics["QLIKE_vs_HAR"] = metrics["QLIKE"] / metrics.loc[BENCH, "QLIKE"]

    mz_rows = []
    for n in names:
        r = mincer_zarnowitz(y, ev[n], horizon=args.horizon)
        mz_rows.append({"model": n, "a": r.a, "se_a": r.se_a, "b": r.b, "se_b": r.se_b,
                        "R2": r.r2, "Wald_a0_b1": r.wald, "p_value": r.pvalue,
                        "at_5pct": "unbiased" if r.pvalue >= 0.05 else "biased"})
    mz = pd.DataFrame(mz_rows)

    se_b = squared_error(y, ev[BENCH])
    ql_b = qlike(rv, vev[BENCH])
    rows = []
    for n in names:
        if n == BENCH:
            continue
        for loss, lm, lb in [("MSE (log)", squared_error(y, ev[n]), se_b),
                             ("QLIKE", qlike(rv, vev[n]), ql_b)]:
            r = diebold_mariano(lm, lb, horizon=args.horizon)
            verdict = ("beats HAR" if r.stat < 0 else "worse than HAR") if r.pvalue < 0.05 \
                else "no significant difference"
            rows.append({"model": n, "loss": loss, "DM_stat": r.stat, "p_value": r.pvalue,
                         "mean_loss_diff": r.mean_diff, "n": r.n, "nw_lags": r.lags,
                         "at_5pct": verdict})
    dm = pd.DataFrame(rows)

    xrows = []
    for generic, base in X_BASE.items():
        n = x_name(generic, suffix)
        if n not in ev or base not in ev:
            continue
        for loss, lm, lb in [("MSE (log)", squared_error(y, ev[n]), squared_error(y, ev[base])),
                             ("QLIKE", qlike(rv, vev[n]), qlike(rv, vev[base]))]:
            r = diebold_mariano(lm, lb, horizon=args.horizon)
            verdict = (f"beats {base}" if r.stat < 0 else f"worse than {base}") \
                if r.pvalue < 0.05 else "no significant difference"
            xrows.append({"model": n, "vs": base, "loss": loss, "DM_stat": r.stat,
                          "p_value": r.pvalue, "at_5pct": verdict})
    dm_x = pd.DataFrame(xrows)

    lw = ds["log_rv_w"].reindex(ev.index)
    lm_ = ds["log_rv_m"].reindex(ev.index)
    spikes = pd.DataFrame({n: change_diagnostics(y, ev[n], lw, lm_) for n in names}).T

    # ---- volatility-targeting backtest -------------------------------------------------
    bt_rows, strat = {}, {}
    nr = ds["next_ret"].reindex(ev.index)
    pre = ds[ds.index < pd.Timestamp(args.test_start)]
    k = bt.gk_to_close_scale(pre["ret_d"], pre["gk"]) if args.scale_to_close else 1.0
    log(f"\nClose-to-close / GK variance ratio, pre-test period: {k:.3f}")
    for n in names:
        w = bt.vol_target_weights(np.log(vev[n]), args.target_vol, args.max_leverage, k)
        strat[n] = bt.strategy_returns(w, nr, args.cost_bps, args.rf)
        bt_rows[n] = bt.performance(strat[n], args.rf, w)
    strat["Buy & hold"] = bt.strategy_returns(pd.Series(1.0, index=nr.index), nr, 0.0, args.rf)
    bt_rows["Buy & hold"] = bt.performance(strat["Buy & hold"], args.rf,
                                           pd.Series(1.0, index=nr.index))
    perf = pd.DataFrame(bt_rows).T
    pd.DataFrame(strat).to_csv(out_dir / "strategy_daily_returns.csv")

    # ---- the same, per N-year window ---------------------------------------------------
    by_period = None
    if args.period_years:
        by_period = evaluate_periods(ev, strat, names, args.period_years, args.horizon,
                                     args.rf, BENCH, var=vev)
        by_period.to_csv(out_dir / f"by_period_{args.period_years}y.csv", index=False)

    # ---- next week's forecast ----------------------------------------------------------
    last = ds.index[-1]
    k_all = bt.gk_to_close_scale(ds["ret_d"], ds["gk"])
    live_log = dict(live)
    live_var = {n: np.exp(v) for n, v in live.items()}
    if latest:
        live_log = {n: v + latest[n][0] for n, v in live.items() if n in latest}
        live_var = {n: np.exp(v + latest[n][1] / 2.0) for n, v in live_log.items()}
    nxt = pd.DataFrame({
        "log_var_5d": live_log,
        "daily_var": live_var,
        "ann_vol_gk_pct": {n: 100 * np.sqrt(252 * v) for n, v in live_var.items()},
        # Same forecast on the close-to-close scale (adds overnight gaps), ratio from all data.
        "ann_vol_close_pct": {n: 100 * np.sqrt(252 * k_all * v) for n, v in live_var.items()},
    })

    metrics.to_csv(out_dir / "metrics.csv")
    dm.to_csv(out_dir / "diebold_mariano.csv", index=False)
    mz.to_csv(out_dir / "mincer_zarnowitz.csv", index=False)
    dm_x.to_csv(out_dir / "diebold_mariano_x_vs_base.csv", index=False)
    spikes.to_csv(out_dir / "spike_anticipation.csv")
    perf.to_csv(out_dir / "backtest.csv")
    if live and (not args.from_forecasts or args.calibrate
                 or Path(args.forecasts_dir or out_dir).resolve() != out_dir.resolve()):
        nxt.to_csv(out_dir / "next_week_forecast.csv")

    pd.set_option("display.width", 220)
    period = f"{ev.index[0].date()} to {ev.index[-1].date()}, {len(ev)} forecasts"
    log(f"\n=== Forecast accuracy, out of sample ({period}) ===")
    log(metrics.to_string(float_format=lambda v: f"{v:.4f}"))
    log("\n=== Mincer-Zarnowitz: actual = a + b * forecast (log variance); "
        "ideal a = 0, b = 1; Newey-West SEs ===")
    log(mz.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    log(f"\n=== Diebold-Mariano vs {BENCH} (negative stat = model has lower loss) ===")
    log(dm.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if len(dm_x):
        inputs = {"-X": "VIX + events", "-VIX": "VIX only", "-EV": "events only"}[suffix]
        log(f"\n=== Diebold-Mariano: X model ({inputs}) vs its own base model ===")
        log(dm_x.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    sp = spikes.copy()
    log(f"\n=== Anticipating changes: next week vs last week ({int(sp['n_spikes_calm'].iloc[0])} "
        f"spikes from calm weeks, {int(sp['n_spikes_normal'].iloc[0])} from normal/high weeks; "
        "spike = log variance up > 0.5) ===")
    log(sp.drop(columns=["n_spikes_calm", "n_spikes_normal"])
          .to_string(float_format=lambda v: f"{v:.3f}"))
    log(f"\n=== Volatility-targeting backtest (target {args.target_vol:.0%}, max "
        f"{args.max_leverage}x, {args.cost_bps} bp cost, rf {args.rf:.2%}) ===")
    log(perf.to_string(float_format=lambda v: f"{v:.3f}"))
    if by_period is not None:
        log(f"\n=== By {args.period_years}-year period ===")
        log(format_period_tables(by_period, BENCH))
    if live:
        log(f"\n=== Forecast for the {args.horizon} trading days after {last.date()} ===")
        log(nxt.to_string(float_format=lambda v: f"{v:.6g}"))

    if not args.no_plots:
        full = {n: f"RMSE {metrics.loc[n, 'RMSE']:.3f}   QLIKE {metrics.loc[n, 'QLIKE']:.3f}"
                for n in names}
        plot_fc = pd.concat([fc[["actual"]], np.log(vf)], axis=1)
        tag = " (calibrated)" if args.calibrate else ""
        plot_forecasts(plot_fc, names, out_dir / "forecasts.png", subtitles=full,
                       title=f"Next-week Nifty 50 volatility: realised vs forecast{tag} "
                             f"(out of sample, {fc.index[0].date()} to {fc.index[-1].date()})")
        plot_backtest(strat, out_dir / "backtest.png")
        if by_period is not None:
            latest_period = by_period["period"].iloc[-1]
            labels = period_labels(fc.index, args.period_years)
            sub = plot_fc[labels == latest_period]
            stats = by_period[by_period["period"] == latest_period].set_index("model")
            subtitles = {n: f"RMSE {stats.loc[n, 'RMSE']:.3f}   QLIKE {stats.loc[n, 'QLIKE']:.3f}"
                         for n in names}
            plot_forecasts(sub, names, out_dir / f"forecasts_{latest_period}.png", subtitles=subtitles,
                           title=f"Next-week Nifty 50 volatility, {latest_period}: realised vs forecast{tag} "
                                 f"(out of sample, to {sub.index[-1].date()})")
        log(f"\nPlots and CSVs written to {out_dir.resolve()}")
    return {"forecasts": fc, "metrics": metrics, "mz": mz, "dm": dm, "dm_x": dm_x,
            "spikes": spikes, "backtest": perf,
            "by_period": by_period, "next_week": nxt}


def _ann_vol(log_var):
    return 100 * np.sqrt(252 * np.exp(log_var))


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_forecasts(ev, names, path, title=None, subtitles=None):
    """Small multiples of realised vs forecast annualised volatility, one panel per model.

    Rows with no realised value yet (the last days) still show the forecast line.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.1 * len(names)), sharex=True,
                             sharey=True)
    actual = _ann_vol(ev["actual"])
    for ax, n in zip(np.atleast_1d(axes), names):
        ax.plot(actual.index, actual, color="#a6a6a6", linewidth=1.0, label="Realised (GK)")
        ax.plot(ev.index, _ann_vol(ev[n]), color=color(n), linewidth=1.6,
                label=f"{n} forecast")
        head = n if not subtitles else f"{n}  |  {subtitles[n]}"
        ax.set_title(head, loc="left", fontsize=10, color="#191919")
        ax.set_ylabel("Ann. vol %", fontsize=8, color="#666666")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        _style(ax)
    fig.suptitle(title or "Next-week Nifty 50 volatility: realised vs forecast (out of sample)",
                 x=0.01, ha="left", fontsize=12, color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_backtest(strat, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    for n, r in strat.items():
        lw = 1.2 if n == "Buy & hold" else 1.6
        a1.plot(r.index, (1 + r).cumprod(), color=color(n), linewidth=lw, label=n)
        a2.plot(r.index, 100 * bt.drawdown_series(r), color=color(n), linewidth=1.2)
    a1.set_yscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

    a1.yaxis.set_major_locator(FixedLocator([0.75, 1, 1.5, 2, 3, 4, 6, 8]))
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a1.yaxis.set_minor_locator(NullLocator())
    a1.yaxis.set_minor_formatter(NullFormatter())
    a1.set_title("Growth of 1 (log scale)", loc="left", fontsize=10, color="#191919")
    a1.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
    a2.set_title("Drawdown %", loc="left", fontsize=10, color="#191919")
    for ax in (a1, a2):
        _style(ax)
    fig.suptitle("Volatility-targeting Nifty 50 strategy, one per forecasting model",
                 x=0.01, ha="left", fontsize=12, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m volpredictor",
                                description="Nifty 50 next-week volatility forecasting study")
    p.add_argument("--ticker", default=TICKER)
    p.add_argument("--start", default="2007-09-01", help="first day of data")
    p.add_argument("--end", default=None, help="last day of data (default: today)")
    p.add_argument("--test-start", default="2016-01-01", help="first out-of-sample forecast")
    p.add_argument("--horizon", type=int, default=5, help="days in the target window")
    p.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    p.add_argument("--refit-every", type=int, default=21,
                   help="refit interval in trading days for HAR, GARCH, LightGBM")
    p.add_argument("--lstm-refit-every", type=int, default=126)
    p.add_argument("--target-vol", type=float, default=0.15)
    p.add_argument("--max-leverage", type=float, default=2.0)
    p.add_argument("--no-scale-to-close", dest="scale_to_close", action="store_false",
                   help="size positions on raw GK vol instead of close-to-close-scaled vol")
    p.add_argument("--cost-bps", type=float, default=2.0)
    p.add_argument("--rf", type=float, default=0.0, help="annual risk-free rate, e.g. 0.065")
    p.add_argument("--period-years", type=int, default=2,
                   help="also score each N-year window separately (0 to skip)")
    p.add_argument("--from-forecasts", action="store_true",
                   help="reuse saved forecasts instead of refitting the models")
    p.add_argument("--forecasts-dir", default=None,
                   help="folder to read saved forecasts from (default: --out)")
    p.add_argument("--calibrate", action="store_true",
                   help="bias-fix each forecast from past errors and convert to variance "
                        "as exp(f + s2/2)")
    p.add_argument("--calibrate-window", type=int, default=504,
                   help="trading days of past forecast errors used by --calibrate")
    p.add_argument("--x-inputs", choices=list(X_INPUTS), default="all",
                   help="extra inputs for the X models: all (VIX + events), vix, or events")
    p.add_argument("--out", default="reports/volatility")
    p.add_argument("--refresh", action="store_true", help="re-download data")
    p.add_argument("--quick", action="store_true", help="fewer LSTM epochs")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    run(parse_args(argv))
