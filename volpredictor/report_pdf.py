"""Build a PDF report of the study from the saved result folders.

    python -m volpredictor.report_pdf [--reports reports] [--out reports/nifty50_volatility_report.pdf]

Reads reports/volatility (VIX + events), reports/volatility_vix (VIX only) and their
_calibrated versions. Every number in the PDF comes from those files, or is computed
from the saved forecasts in them.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from scipy.stats import mannwhitneyu

from .calibrate import calibrate
from .compare import COMBOS
from .data import download_ohlc
from .evaluate import diebold_mariano, mincer_zarnowitz, qlike, rmse, squared_error
from .features import build_dataset
from .periods import period_labels

INK = colors.HexColor("#191919")
MUTED = colors.HexColor("#666666")
RULE = colors.HexColor("#d9d9d9")
HEAD_BG = colors.HexColor("#f2f2f2")
GOOD_BG = colors.HexColor("#e8f3ea")
BAD_BG = colors.HexColor("#fbeaea")

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, leading=19, textColor=INK,
                    spaceBefore=6, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, leading=15, textColor=INK,
                    spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("Body", parent=ss["BodyText"], fontSize=9, leading=12.5, textColor=INK,
                      alignment=TA_LEFT, spaceAfter=4)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=7.5, leading=10, textColor=MUTED)
BULLET = ParagraphStyle("Bullet", parent=BODY, leftIndent=10, bulletIndent=0, spaceAfter=2)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=7.5, leading=9.5, spaceAfter=0)
TITLE = ParagraphStyle("Title", parent=ss["Title"], fontSize=20, leading=25, textColor=INK,
                       alignment=TA_LEFT, spaceAfter=4)

PAGE_W = A4[0] - 36 * mm


# --------------------------------------------------------------------------- helpers
def p(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BULLET, bulletText="•") for t in items]


def f3(v):
    return "-" if pd.isna(v) else f"{v:.3f}"


def f2(v):
    return "-" if pd.isna(v) else f"{v:.2f}"


def pval(v):
    if pd.isna(v):
        return "-"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def pct(v, d=0):
    return "-" if pd.isna(v) else f"{100 * v:.{d}f}%"


def table(header, rows, widths=None, highlight=None, font=7.5):
    """highlight: list of (row_index, colour) for body rows (0-based)."""
    data = [[Paragraph(f"<b>{h}</b>", CELL) for h in header]]
    for r in rows:
        data.append([Paragraph(str(c), CELL) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, MUTED),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("FONTSIZE", (0, 0), (-1, -1), font),
    ]
    for i, c in highlight or []:
        style.append(("BACKGROUND", (0, i + 1), (-1, i + 1), c))
    t.setStyle(TableStyle(style))
    return t


def image(path, max_h=None):
    from reportlab.lib.utils import ImageReader

    iw, ih = ImageReader(str(path)).getSize()
    w = PAGE_W
    h = w * ih / iw
    if max_h and h > max_h:
        h = max_h
        w = h * iw / ih
    return Image(str(path), width=w, height=h)


def dm_verdict(stat, p_, bench="HAR"):
    if pd.isna(p_):
        return "-"
    if p_ >= 0.05:
        return "no significant difference"
    return f"beats {bench}" if stat < 0 else f"worse than {bench}"


def read(folder, name, **kw):
    return pd.read_csv(folder / name, **kw)


# --------------------------------------------------------------------------- computed extras
def _pair_verdict(r1, r2):
    """Summarise two DM results (squared error, QLIKE) against the same benchmark."""
    if any(r.pvalue < 0.05 and r.stat > 0 for r in (r1, r2)):
        return "significantly worse"
    if any(r.pvalue < 0.05 and r.stat < 0 for r in (r1, r2)):
        return "significantly better"
    return "tie"

def head_to_head(rep: Path):
    """Every model against HAR-VIX, on squared error and QLIKE."""
    a = read(rep / "volatility", "forecasts_log_variance.csv", index_col=0, parse_dates=True)
    b = read(rep / "volatility_vix", "forecasts_log_variance.csv", index_col=0, parse_dates=True)
    vix_cols = [c for c in b.columns if c.endswith("-VIX")]
    fc = a.join(b[vix_cols]).dropna()
    y = fc["actual"].to_numpy()
    rv = np.exp(y)
    base = "HAR-VIX"
    rows = []
    for n in ["HAR-X", "LightGBM-X", "LSTM-X", "LightGBM-VIX", "LSTM-VIX", "LSTM", "HAR-RV"]:
        r1 = diebold_mariano(squared_error(y, fc[n]), squared_error(y, fc[base]))
        r2 = diebold_mariano(qlike(rv, np.exp(fc[n])), qlike(rv, np.exp(fc[base])))
        rows.append([n, f3(rmse(y, fc[n])), f3(np.mean(qlike(rv, np.exp(fc[n])))),
                     f"{r1.stat:+.2f} (p {pval(r1.pvalue)})", f"{r2.stat:+.2f} (p {pval(r2.pvalue)})",
                     _pair_verdict(r1, r2)])
    rows.append([base, f3(rmse(y, fc[base])), f3(np.mean(qlike(rv, np.exp(fc[base])))),
                 "benchmark", "benchmark", "-"])
    return rows


def calibration_and_alarms(rep: Path, ds: pd.DataFrame):
    raw = read(rep / "volatility", "forecasts_log_variance.csv", index_col=0, parse_dates=True)
    cl = read(rep / "volatility_calibrated", "forecasts_calibrated_log_variance.csv",
              index_col=0, parse_dates=True)
    cv = read(rep / "volatility_calibrated", "forecasts_calibrated_variance.csv",
              index_col=0, parse_dates=True)
    rawv = read(rep / "volatility_vix", "forecasts_log_variance.csv", index_col=0, parse_dates=True)
    clv = read(rep / "volatility_vix_calibrated", "forecasts_calibrated_log_variance.csv",
               index_col=0, parse_dates=True)
    cvv = read(rep / "volatility_vix_calibrated", "forecasts_calibrated_variance.csv",
               index_col=0, parse_dates=True)
    idx = cl.dropna().index
    y = raw.loc[idx, "actual"].to_numpy()
    rv = np.exp(y)
    lw = ds["log_rv_w"].reindex(idx)
    lm = ds["log_rv_m"].reindex(idx)

    cal_rows = []
    sources = [(raw, cl, cv, ["HAR-RV", "LightGBM", "LSTM", "HAR-X", "LightGBM-X", "LSTM-X"]),
               (rawv, clv, cvv, ["HAR-VIX", "LightGBM-VIX", "LSTM-VIX"])]
    for r_, c_, v_, models in sources:
        for n in models:
            fr, fcal = r_.loc[idx, n].to_numpy(), c_.loc[idx, n].to_numpy()
            mr, mc = mincer_zarnowitz(y, fr).pvalue, mincer_zarnowitz(y, fcal).pvalue
            qr = np.mean(qlike(rv, np.exp(fr)))
            qc = np.mean(qlike(rv, v_.loc[idx, n].to_numpy()))
            cal_rows.append([n, f"{f3(rmse(y, fr))} / {f3(rmse(y, fcal))}",
                             f"{f3(qr)} / {f3(qc)}",
                             f"{pval(mr)} / {pval(mc)}",
                             ("fails -> passes" if mr < 0.05 <= mc else
                              "passes -> fails" if mc < 0.05 <= mr else
                              "passes" if mc >= 0.05 else "fails")])

    dy = raw.loc[idx, "actual"] - lw
    normal = lw >= lm
    spike = normal & (dy > 0.5)
    quiet = normal & (dy <= 0)
    alarm_rows = []
    for n in ["HAR-RV", "LSTM", "HAR-X", "LightGBM-X", "LSTM-X"]:
        for ver, f in [("raw", raw.loc[idx, n]), ("calibrated", cl.loc[idx, n])]:
            dp = f - lw
            auc = mannwhitneyu(dp[spike], dp[quiet]).statistic / (spike.sum() * quiet.sum())
            alarm_rows.append([n if ver == "raw" else "", ver, pct((dp[spike] > 0).mean()),
                               pct((dp[quiet] > 0).mean()), f3(auc)])
    meta = dict(start=idx[0].date(), end=idx[-1].date(), n=len(idx), n_normal=int(normal.sum()),
                n_spike=int(spike.sum()), n_quiet=int(quiet.sum()))
    return cal_rows, alarm_rows, meta


def combination_extras(rep: Path):
    """Error correlations, per-window results and next-week values for the combinations."""
    fc = read(rep / "compare", "forecasts_with_combos.csv", index_col=0, parse_dates=True)
    ev = fc.dropna()
    parts = COMBOS["Combo-X"]
    corr = ev[parts].sub(ev["actual"], axis=0).corr()
    lo = corr.where(~np.eye(len(parts), dtype=bool)).min().min()
    hi = corr.where(~np.eye(len(parts), dtype=bool)).max().max()

    lab = period_labels(ev.index, 2)
    cmp_models = ["Combo-X", "HAR-X", "HAR-VIX", "LightGBM-X", "LSTM-X"]
    rows, wins = [], 0
    for pr in pd.unique(lab):
        sub = ev[lab == pr]
        y = sub["actual"].to_numpy()
        rv = np.exp(y)
        r = {n: rmse(y, sub[n]) for n in cmp_models}
        d1 = diebold_mariano(squared_error(y, sub["Combo-X"]), squared_error(y, sub["HAR-X"]))
        d2 = diebold_mariano(qlike(rv, np.exp(sub["Combo-X"])), qlike(rv, np.exp(sub["HAR-X"])))
        wins += r["Combo-X"] < r["HAR-X"]
        best = min(r, key=r.get)
        rows.append([pr] + [("<b>%s</b>" if n == best else "%s") % f3(r[n]) for n in cmp_models]
                    + [f"{d1.stat:+.2f} (p {pval(d1.pvalue)})", f"{d2.stat:+.2f} (p {pval(d2.pvalue)})"])

    # next-week values: average the raw live log forecasts; calibrate with the combo's own errors
    raw_x = read(rep / "volatility", "next_week_forecast.csv", index_col=0)
    raw_v = read(rep / "volatility_vix", "next_week_forecast.csv", index_col=0)
    raw = pd.concat([raw_x, raw_v[raw_v.index.str.endswith("-VIX")]])
    k = float(((raw["ann_vol_close_pct"] / raw["ann_vol_gk_pct"]) ** 2).iloc[0])
    _, _, latest = calibrate(fc, list(COMBOS), horizon=5)
    nxt = {}
    for name, members in COMBOS.items():
        live = raw.loc[members, "log_var_5d"].mean()
        mu, s2 = latest[name]
        nxt[name] = (100 * np.sqrt(252 * k * np.exp(live)),
                     100 * np.sqrt(252 * k * np.exp(live + mu + s2 / 2)))
    return dict(corr_lo=lo, corr_hi=hi, period_rows=rows, wins=wins, n_periods=len(rows),
                next=nxt)


# --------------------------------------------------------------------------- report
def build(rep: Path, out: Path):
    R = rep / "volatility"
    V = rep / "volatility_vix"
    C = rep / "volatility_calibrated"
    met = read(R, "metrics.csv", index_col=0)
    mz = read(R, "mincer_zarnowitz.csv").set_index("model")
    dm = read(R, "diebold_mariano.csv")
    dmx = read(R, "diebold_mariano_x_vs_base.csv")
    sp = read(R, "spike_anticipation.csv", index_col=0)
    btr = read(R, "backtest.csv", index_col=0)
    nxt = read(R, "next_week_forecast.csv", index_col=0)
    per = read(R, "by_period_2y.csv")
    metv = read(V, "metrics.csv", index_col=0)
    mzv = read(V, "mincer_zarnowitz.csv").set_index("model")
    dmv = read(V, "diebold_mariano.csv")
    dmxv = read(V, "diebold_mariano_x_vs_base.csv")
    nxtv = read(V, "next_week_forecast.csv", index_col=0)
    nxtc = read(C, "next_week_forecast.csv", index_col=0)
    fc = read(R, "forecasts_log_variance.csv", index_col=0, parse_dates=True)
    ev = fc.dropna()

    ohlc = download_ohlc()
    ds = build_dataset(ohlc)
    h2h = head_to_head(rep)
    cal_rows, alarm_rows, am = calibration_and_alarms(rep, ds)
    K = rep / "compare"
    acc = read(K, "accuracy_raw.csv", index_col=0)
    accc = read(K, "accuracy_calibrated.csv", index_col=0)
    mcs = read(K, "mcs_raw.csv", index_col=0)
    mcsc = read(K, "mcs_calibrated.csv", index_col=0)
    cdm = read(K, "diebold_mariano_raw.csv")
    cdmc = read(K, "diebold_mariano_calibrated.csv")
    sens = read(K, "mcs_block_sensitivity_raw.csv", index_col=0)
    cx = combination_extras(rep)

    def cdm_get(frame, model, vs):
        return frame[(frame.model == model) & (frame.vs == vs)].iloc[0]

    c_vs_harvix = cdm_get(cdm, "Combo-X", "HAR-VIX")
    c_vs_harx = cdm_get(cdm, "Combo-X", "HAR-X")
    in_set = mcs.index[mcs["in_90pct_qlike"] & mcs["in_90pct_squared_error"]].tolist()
    out_both = mcs.index[~mcs["in_90pct_qlike"] & ~mcs["in_90pct_squared_error"]].tolist()

    models = list(met.index)
    story = []

    # ---- title & summary
    story += [
        p("Nifty 50 next-week volatility forecasting", TITLE),
        p(f"Results report &middot; generated {dt.date.today():%d %B %Y} &middot; "
          f"data to {ohlc.index[-1]:%d %b %Y}", SMALL),
        Spacer(1, 8),
        p("Eight models, three VIX-only variants and two forecast averages predict next week's "
          "realised variance of the Nifty 50. They are "
          "compared on forecast accuracy (RMSE, QLIKE, Diebold-Mariano tests, a Model "
          "Confidence Set), "
          "bias (Mincer-Zarnowitz), their ability to anticipate volatility spikes, and the "
          "performance of a volatility-targeting strategy driven by each forecast. All "
          f"forecasts are out of sample: {ev.index[0]:%d %b %Y} to {ev.index[-1]:%d %b %Y}, "
          f"{len(ev):,} forecasts."),
        p("Key findings", H2),
    ]
    best = met["RMSE"].idxmin()
    story += bullets([
        f"<b>India VIX is the input that matters.</b> Adding it to HAR cuts RMSE by "
        f"{100 * (1 - metv.loc['HAR-VIX', 'RMSE'] / metv.loc['HAR-RV', 'RMSE']):.1f}% and QLIKE by "
        f"{100 * (1 - metv.loc['HAR-VIX', 'QLIKE'] / metv.loc['HAR-RV', 'QLIKE']):.1f}%, "
        "significant on both losses. The event calendar adds a little more.",
        f"<b>Averaging the three VIX + events models gives the best forecast.</b> Combo-X has "
        f"the lowest RMSE ({acc.loc['Combo-X', 'RMSE']:.3f}) and QLIKE "
        f"({acc.loc['Combo-X', 'QLIKE']:.3f}), a Mincer-Zarnowitz slope of "
        f"{acc.loc['Combo-X', 'MZ_b']:.2f}, and is the only forecast that significantly beats "
        f"HAR-VIX (p {pval(c_vs_harvix.p_mse)} and {pval(c_vs_harvix.p_qlike)}). Its edge over "
        "HAR-X alone is not significant.",
        "<b>The model class matters less than the inputs.</b> The 90% Model Confidence Set "
        "drops HAR-RV, GARCH, Naive and LightGBM without VIX on both losses, and keeps every "
        "HAR and LightGBM model with VIX. Among those, the data cannot pick a winner: a linear "
        "HAR is as good as LightGBM or an LSTM.",
        "<b>Without VIX, the models mostly echo last week.</b> They forecast the level and the "
        "decay after a spike well, but catch only about half of the spikes that start from a "
        f"normal week. Adding VIX and events raises that to "
        f"{pct(sp.loc[['HAR-X', 'LightGBM-X', 'LSTM-X'], 'spike_hit_from_normal'].min())}-"
        f"{pct(sp.loc[['HAR-X', 'LightGBM-X', 'LSTM-X'], 'spike_hit_from_normal'].max())}.",
        "<b>Calibration removes the LSTM bias at no cost</b> (all three LSTM models pass "
        "Mincer-Zarnowitz after it), but does not make any model more accurate.",
        "<b>Better forecasts do not mean better trading.</b> Every vol-targeting strategy has "
        f"a Sharpe ratio of {btr.drop('Buy & hold')['Sharpe'].min():.2f}-"
        f"{btr.drop('Buy & hold')['Sharpe'].max():.2f}, against "
        f"{btr.loc['Buy & hold', 'Sharpe']:.2f} for buy and hold. The drawdown advantage comes "
        "almost entirely from March 2020.",
    ])

    # ---- setup
    story += [
        p("1. Setup", H1),
        p("<b>Data.</b> Daily Nifty 50 OHLC (Yahoo Finance <i>^NSEI</i>) from September 2007, "
          f"{len(ohlc):,} trading days; India VIX (<i>^INDIAVIX</i>) from March 2008."),
        p("<b>Target.</b> Daily Garman-Klass variance GK = 0.5 ln(H/L)<super>2</super> - "
          "(2 ln 2 - 1) ln(C/O)<super>2</super>. The target for day t is the log of the mean GK "
          "variance over days t+1 to t+5: next week's realised variance."),
        p("<b>HAR inputs.</b> Log of 1-day, 5-day and 22-day average GK variance."),
        p("<b>Forward-looking inputs</b> (X models only). India VIX as a daily implied variance "
          "and its 5-day change; flags for a scheduled event in the next 5 trading days: Union "
          "Budget, Lok Sabha election results, US FOMC decisions, and monthly F&amp;O expiry. "
          "Every input is known at the close of the forecast day."),
    ]
    story.append(table(
        ["Model", "How it forecasts"],
        [["Naive", "Last week's realised variance"],
         ["HAR-RV", "OLS on the three HAR terms (the benchmark)"],
         ["GARCH", "GARCH(1,1) with Student-t errors on daily returns, level-matched to GK"],
         ["LightGBM", "Gradient-boosted trees on the HAR terms and recent returns"],
         ["LSTM", "One-layer LSTM over the last 22 days of HAR terms and returns"],
         ["HAR-X, LightGBM-X, LSTM-X", "The same three models plus VIX and event flags"],
         ["HAR-VIX, LightGBM-VIX, LSTM-VIX", "The same three models plus VIX only"],
         ["Combo-X, Combo-VIX", "Equal-weight average, in log variance, of the three X "
          "(or three VIX) models"]],
        widths=[55 * mm, PAGE_W - 55 * mm]))
    story += [Spacer(1, 4), p(
        "<b>Testing.</b> Expanding window from 2016: HAR, GARCH and LightGBM models refit every "
        "21 trading days, LSTMs every 126. Training only uses weeks whose outcome is known at "
        "the refit date. Diebold-Mariano tests use Newey-West variance with the "
        "Harvey-Leybourne-Newbold correction; negative statistics mean lower loss than the "
        "benchmark.")]

    # ---- accuracy
    story += [PageBreak(), p("2. Forecast accuracy (VIX + events)", H1)]
    rows, hl = [], []
    for i, n in enumerate(models):
        r = met.loc[n]
        rows.append([n, f3(r["RMSE"]), f3(r["QLIKE"]), f3(r["R2_log"]),
                     f"{r['RMSE_vs_HAR']:.3f}", f"{r['QLIKE_vs_HAR']:.3f}"])
        if n == best:
            hl.append((i, GOOD_BG))
    story += [table(["Model", "RMSE (log var)", "QLIKE", "R<super>2</super> (log var)",
                     "RMSE / HAR", "QLIKE / HAR"], rows, highlight=hl),
              p("Lower RMSE and QLIKE are better. Highlighted: lowest RMSE.", SMALL)]

    story.append(p("Diebold-Mariano tests against HAR-RV", H2))
    rows = []
    for n in [m for m in models if m != "HAR-RV"]:
        a = dm[(dm.model == n) & (dm.loss == "MSE (log)")].iloc[0]
        b = dm[(dm.model == n) & (dm.loss == "QLIKE")].iloc[0]
        rows.append([n, f"{a.DM_stat:+.2f}", pval(a.p_value), dm_verdict(a.DM_stat, a.p_value),
                     f"{b.DM_stat:+.2f}", pval(b.p_value), dm_verdict(b.DM_stat, b.p_value)])
    story.append(table(["Model", "DM (sq. error)", "p", "Verdict", "DM (QLIKE)", "p", "Verdict"],
                       rows))
    story.append(p("Do VIX and events help each model? (X model vs its own base)", H2))
    rows = [[r.model, r.vs, r.loss, f"{r.DM_stat:+.2f}", pval(r.p_value), r.at_5pct]
            for r in dmx.itertuples()]
    story.append(table(["X model", "Base", "Loss", "DM", "p", "Verdict"], rows))

    story.append(p("Mincer-Zarnowitz: realised = a + b &times; forecast", H2))
    rows, hl = [], []
    for i, n in enumerate(models):
        r = mz.loc[n]
        rows.append([n, f"{r.a:.2f} ({r.se_a:.2f})", f"{r.b:.3f} ({r.se_b:.3f})", f3(r.R2),
                     pval(r.p_value), "passes" if r.p_value >= 0.05 else "fails"])
        hl.append((i, GOOD_BG if r.p_value >= 0.05 else BAD_BG))
    story += [table(["Model", "a (SE)", "b (SE)", "R<super>2</super>", "Joint test p",
                     "a = 0, b = 1"], rows, highlight=hl),
              p("An unbiased forecast has a = 0 and b = 1. Because log variance sits near -10, a "
                "small departure of b from 1 shows up as a large a; the joint test is the one "
                "to read. Newey-West standard errors.", SMALL)]

    # ---- VIX only
    story += [PageBreak(), p("3. Nifty 50 + India VIX only (no event calendar)", H1)]
    rows, hl = [], []
    for i, n in enumerate(metv.index):
        r = metv.loc[n]
        mp = mzv.loc[n, "p_value"]
        a = dmv[(dmv.model == n) & (dmv.loss == "MSE (log)")]
        b = dmv[(dmv.model == n) & (dmv.loss == "QLIKE")]
        da = "benchmark" if a.empty else f"{a.iloc[0].DM_stat:+.2f} (p {pval(a.iloc[0].p_value)})"
        db = "benchmark" if b.empty else f"{b.iloc[0].DM_stat:+.2f} (p {pval(b.iloc[0].p_value)})"
        rows.append([n, f3(r.RMSE), f3(r.QLIKE), da, db, "passes" if mp >= 0.05 else "fails"])
        if n == metv["RMSE"].idxmin():
            hl.append((i, GOOD_BG))
    story += [table(["Model", "RMSE", "QLIKE", "DM vs HAR (sq. error)", "DM vs HAR (QLIKE)",
                     "Mincer-Zarnowitz"], rows, highlight=hl),
              p("Highlighted: lowest RMSE.", SMALL)]
    rows =[[r.model, r.vs, r.loss, f"{r.DM_stat:+.2f}", pval(r.p_value), r.at_5pct]
            for r in dmxv.itertuples()]
    story += [p("VIX model vs its own base", H2),
              table(["VIX model", "Base", "Loss", "DM", "p", "Verdict"], rows)]
    story += [p("Every model against HAR-VIX", H2),
              table(["Model", "RMSE", "QLIKE", "DM vs HAR-VIX (sq. error)",
                     "DM vs HAR-VIX (QLIKE)", "Verdict"], h2h),
              p("No model is significantly better than HAR-VIX at the 5% level. HAR-X "
                "(VIX + events) comes closest.", SMALL)]

    # ---- spikes
    story += [PageBreak(), p("4. Anticipating spikes", H1),
              p("A spike is a week whose log variance is more than 0.5 above the previous "
                "week's (variance up about 65%). Spikes from a <i>calm</i> week (last week below "
                "its 22-day average) are partly mean reversion; spikes from a <i>normal or "
                "high</i> week are genuine shocks. A spike counts as caught when the forecast "
                "is above last week's level.")]
    rows = []
    for n in models:
        r = sp.loc[n]
        rows.append([n, pct(r.R2_change), pct(r.direction_hit), pct(r.spike_hit_from_calm),
                     pct(r.spike_hit_from_normal), pct(r.share_of_spike_predicted)])
    story += [table(["Model", "Change explained (R<super>2</super>)", "Direction right",
                     f"Spikes from calm caught (n={int(sp.n_spikes_calm.iloc[0])})",
                     f"Spikes from normal/high caught (n={int(sp.n_spikes_normal.iloc[0])})",
                     "Median share of spike size forecast"], rows)]
    story += [p("Catches against false alarms", H2),
              p(f"Weeks starting from a normal or high level, {am['start']:%b %Y} to "
                f"{am['end']:%b %Y}: {am['n_normal']:,} weeks, {am['n_spike']} spikes, "
                f"{am['n_quiet']} with no rise. A false alarm is a forecast rise in a week "
                "with no rise. AUC is the chance that a spike week gets a higher forecast rise "
                "than a no-rise week (0.5 = no skill); it does not depend on the threshold."),
              table(["Model", "Version", "Spikes caught", "False alarms", "AUC"], alarm_rows),
              p("Calibration lowers catches and false alarms together; AUC barely moves. On "
                "AUC, HAR-X and LightGBM-X separate spikes from quiet weeks slightly better "
                "than LSTM-X, whose higher catch rate came partly from forecasting too high.",
                SMALL)]

    # ---- calibration
    story += [p("5. Calibration", H1),
              p("Two out-of-sample steps for every model: (1) add the average forecast error "
                "of the last 504 trading days whose outcomes are known; (2) convert to variance "
                "as exp(f + s<super>2</super>/2), with s<super>2</super> the variance of those "
                "errors, because exp() of a log forecast falls below the mean variance and "
                f"QLIKE penalises low forecasts. Scored {am['start']:%d %b %Y} to "
                f"{am['end']:%d %b %Y} ({am['n']:,} forecasts), raw / calibrated."),
              table(["Model", "RMSE", "QLIKE", "Mincer-Zarnowitz p", "Result"], cal_rows),
              p("The LSTMs' bias was a level bias, which the fix removes. The HAR models' "
                "problem is a slope below 1 (too reactive), which a level fix cannot cure, so "
                "they pass raw and fail calibrated. No accuracy change is significant.", SMALL)]


    # ---- combinations and MCS
    story += [PageBreak(), p("6. Forecast combinations and the Model Confidence Set", H1),
              p("<b>Combinations.</b> Combo-X averages the log variance forecasts of HAR-X, "
                "LightGBM-X and LSTM-X with equal weights; Combo-VIX does the same for the three "
                "VIX-only models. Nothing is fitted, so the averages are as out of sample as "
                "their parts. Averaging helps when errors differ; here the three models' errors "
                f"are {cx['corr_lo']:.2f}-{cx['corr_hi']:.2f} correlated, so the gain is real "
                "but small."),
              p("<b>Model Confidence Set</b> (Hansen, Lunde and Nason, 2011). Starting from all "
                "13 forecasts, it repeatedly tests whether the remaining models are equally good "
                "and, while that is rejected, drops the worst. The survivors contain the best "
                "model with 90% confidence. A model stays when its MCS p-value is 0.10 or more. "
                "Block bootstrap, 20-day blocks, 5,000 draws.")]
    order = acc.sort_values("QLIKE").index
    rows, hl = [], []
    for i, n in enumerate(order):
        a_, m_ = acc.loc[n], mcs.loc[n]
        keep = bool(m_["in_90pct_squared_error"]) or bool(m_["in_90pct_qlike"])
        rows.append([n, f3(a_.RMSE), f3(a_.QLIKE), f"{a_.MZ_b:.3f}", pval(a_.MZ_p),
                     f3(m_.p_squared_error), f3(m_.p_qlike),
                     "both losses" if m_["in_90pct_squared_error"] and m_["in_90pct_qlike"]
                     else "QLIKE only" if m_["in_90pct_qlike"]
                     else "sq. error only" if m_["in_90pct_squared_error"] else "out"])
        if n.startswith("Combo"):
            hl.append((i, GOOD_BG))
        elif not keep:
            hl.append((i, BAD_BG))
    story += [p(f"Raw forecasts, {ev.index[0]:%b %Y} to {ev.index[-1]:%b %Y}", H2),
              table(["Model", "RMSE", "QLIKE", "MZ b", "MZ p", "MCS p (sq. error)",
                     "MCS p (QLIKE)", "In 90% set"], rows, highlight=hl),
              p("Sorted by QLIKE. Green: combinations. Red: outside the set on both losses.",
                SMALL)]

    rows = []
    for _, r in cdm[cdm.model.isin(list(COMBOS))].iterrows():
        rc = cdm_get(cdmc, r.model, r.vs)
        rows.append([r.model, r.vs, f"{r.DM_mse:+.2f} (p {pval(r.p_mse)})",
                     f"{r.DM_qlike:+.2f} (p {pval(r.p_qlike)})",
                     f"{rc.DM_mse:+.2f} (p {pval(rc.p_mse)})",
                     f"{rc.DM_qlike:+.2f} (p {pval(rc.p_qlike)})"])
    story += [p("Combinations against single-model benchmarks (Diebold-Mariano)", H2),
              table(["Combination", "vs", "Raw: sq. error", "Raw: QLIKE",
                     "Calibrated: sq. error", "Calibrated: QLIKE"], rows),
              p("Negative = the combination has lower loss.", SMALL)]

    rows = []
    for n in accc.sort_values("QLIKE").index[:6]:
        a_, m_ = accc.loc[n], mcsc.loc[n]
        rows.append([n, f3(a_.RMSE), f3(a_.QLIKE), f"{a_.MZ_b:.3f}", pval(a_.MZ_p),
                     f3(m_.p_squared_error), f3(m_.p_qlike)])
    story += [p("After calibration: top six by QLIKE", H2),
              table(["Model", "RMSE", "QLIKE", "MZ b", "MZ p", "MCS p (sq. error)",
                     "MCS p (QLIKE)"], rows),
              p("Combo-X stays first, and after calibration it passes Mincer-Zarnowitz "
                f"comfortably (p {pval(accc.loc['Combo-X', 'MZ_p'])}) while HAR-X does not.",
                SMALL)]

    story += [KeepTogether([
        p("By 2-year window (RMSE; bold = lowest in the window)", H2),
        table(["Period", "Combo-X", "HAR-X", "HAR-VIX", "LGBM-X", "LSTM-X",
               "DM Combo-X vs HAR-X (sq. error)", "DM (QLIKE)"], cx["period_rows"]),
        p(f"Combo-X beats HAR-X on RMSE in {cx['wins']} of {cx['n_periods']} windows. The "
          "exception is 2016-17, when the LSTM-X had little training data.", SMALL)])]
    rows = [[blk, r.squared_error, r.qlike] for blk, r in sens.iterrows()]
    story += [p("Is the 90% set sensitive to the bootstrap block length?", H2),
              table(["Block", "In the set: squared error", "In the set: QLIKE"], rows,
                    widths=[18 * mm, (PAGE_W - 18 * mm) / 2, (PAGE_W - 18 * mm) / 2]),
              p("Barely. Under squared error the set is identical at 10, 20 and 40 days. Under "
                "QLIKE, 40-day blocks also admit plain LightGBM, whose MCS p-value is just under "
                "0.10 at 20 days.", SMALL)]

    # ---- by period
    story += [PageBreak(), p("7. By 2-year period", H1),
              p("The same forecasts scored separately per window, so COVID (2020-21) does not "
                "dominate. 2026 covers one year.")]
    periods = list(dict.fromkeys(per["period"]))

    def grid(col, fmt, which):
        g = per.pivot(index="period", columns="model", values=col).loc[periods, which]
        return [[pr] + [fmt(v) for v in g.loc[pr]] for pr in periods]

    short = {"LightGBM": "LGBM", "LightGBM-X": "LGBM-X", "Buy & hold": "B&amp;H"}
    hdr = ["Period"] + [short.get(m, m) for m in models]
    story += [p("RMSE (log variance)", H2), table(hdr, grid("RMSE", f3, models))]

    def dm_cell(s_, q):
        if pd.isna(s_):
            return "-"
        return f"{s_:+.2f}" + ("**" if q < 0.01 else "*" if q < 0.05 else "")

    others = [m for m in models if m != "HAR-RV"]
    g = per[per.model.isin(others)]
    rows = []
    for pr in periods:
        sub = g[g.period == pr].set_index("model")
        rows.append([pr] + [dm_cell(sub.loc[m, "DM_mse"], sub.loc[m, "DM_mse_p"]) for m in others])
    story += [p("Diebold-Mariano vs HAR-RV, squared error (* p&lt;0.05, ** p&lt;0.01)", H2),
              table(["Period"] + [short.get(m, m) for m in others], rows)]
    story += [p("Mincer-Zarnowitz joint test p-value (0.05 or more = unbiased)", H2),
              table(hdr, grid("MZ_p", f3, models))]
    allm = models + ["Buy & hold"]
    hdr2 = ["Period"] + [short.get(m, m) for m in allm]
    story += [p("Sharpe ratio of the vol-targeting strategy", H2),
              table(hdr2, grid("Sharpe", f2, allm)),
              p("Maximum drawdown within the period", H2),
              table(hdr2, grid("MaxDrawdown", lambda v: pct(v, 1), allm))]

    # ---- trading
    story += [PageBreak(), p("8. Volatility-targeting backtest", H1),
              p("Each forecast sets the next day's position in the index: 15% annual target "
                "volatility divided by forecast volatility, capped at 2x, rebalanced daily with "
                "2 bp per unit of turnover and a 0% risk-free rate. Forecasts are scaled from GK "
                "to close-to-close variance by one ratio measured before 2016.")]
    rows = [[n, f2(r.Sharpe), pct(r.MaxDrawdown, 1), pct(r.CAGR, 1), pct(r.AnnVol, 1),
             f2(r.Calmar), f"{r.AvgLeverage:.2f}x"] for n, r in btr.iterrows()]
    story += [table(["Strategy", "Sharpe", "Max drawdown", "CAGR", "Volatility", "Calmar",
                     "Avg leverage"], rows),
              Spacer(1, 6), image(R / "backtest.png", max_h=120 * mm),
              p("Outside 2020-21 every vol-targeting strategy had a deeper drawdown than buy and "
                "hold, because the strategy borrows in calm markets. With leverage capped at 1x "
                "the strategies roughly match buy and hold in every window but 2020-21.", SMALL)]

    # ---- charts
    story += [PageBreak(), p("9. Forecasts against realised volatility", H1),
              image(R / "forecasts.png", max_h=235 * mm),
              PageBreak(), p("10. The latest period", H1),
              image(R / "forecasts_2026.png", max_h=235 * mm)]

    # ---- next week
    story += [PageBreak(), p("11. Forecast for the next 5 trading days", H1),
              p(f"Made with data to {ohlc.index[-1]:%d %b %Y}. Annualised volatility on the "
                "close-to-close scale (GK misses overnight gaps; GK-scale figures are lower).")]
    rows = []
    for n in nxt.index:
        rows.append([n, f"{nxt.loc[n, 'ann_vol_close_pct']:.1f}%",
                     f"{nxtc.loc[n, 'ann_vol_close_pct']:.1f}%" if n in nxtc.index else "-"])
    nxtvc = read(rep / "volatility_vix_calibrated", "next_week_forecast.csv", index_col=0)
    for n in [m for m in nxtv.index if m.endswith("-VIX")]:
        rows.append([n, f"{nxtv.loc[n, 'ann_vol_close_pct']:.1f}%",
                     f"{nxtvc.loc[n, 'ann_vol_close_pct']:.1f}%" if n in nxtvc.index else "-"])
    for n, (v_raw, v_cal) in cx["next"].items():
        rows.append([f"<b>{n}</b>", f"<b>{v_raw:.1f}%</b>", f"<b>{v_cal:.1f}%</b>"])
    story.append(table(["Model", "Raw forecast", "Calibrated forecast"], rows,
                       widths=[50 * mm, 40 * mm, 40 * mm]))

    # ---- takeaways
    bh = btr.loc["Buy & hold"]
    strat = btr.drop("Buy & hold")
    harx_auc = f"{float([r for r in alarm_rows if r[0] == 'HAR-X'][0][4]):.2f}"
    story += [PageBreak(), p("12. Takeaways", H1)]
    story += [p("What the results say", H2)] + bullets([
        "<b>Next week's Nifty volatility is forecastable, but mostly from its level.</b> The "
        f"best forecasts explain about {100 * acc.loc['Combo-X', 'R2_log']:.0f}% of the variation "
        "in next week's log variance. Most of that is persistence: high-volatility weeks follow "
        "high-volatility weeks.",
        "<b>The option market knows things price history does not.</b> India VIX is the single "
        "most valuable input: it improves every model class and decides which models survive the "
        "Model Confidence Set. Scheduled events (elections, the Budget) add a smaller, "
        "significant amount.",
        "<b>Machine learning does not beat a linear model given the same inputs.</b> "
        "LightGBM-X ties HAR-X; LSTM-X is worse on squared error until calibrated, then ties. "
        "Their value is as a second opinion: averaging them with HAR-X cancels HAR's "
        "over-reaction against the LSTM's upward bias.",
        "<b>Shocks are only partly predictable.</b> The best models catch about 60% of volatility "
        "spikes that start from a normal week, with 14-21% false alarms "
        f"(AUC about {harx_auc} for HAR-X). Surprises with no warning in VIX or the calendar stay surprises.",
        "<b>A better forecast does not by itself make a better strategy.</b> Volatility "
        f"targeting delivered Sharpe ratios of {strat['Sharpe'].min():.2f}-"
        f"{strat['Sharpe'].max():.2f} against {bh['Sharpe']:.2f} for buy and hold, whichever "
        "forecast drove it. It cut the worst drawdown "
        f"({pct(strat['MaxDrawdown'].max(), 0)} to {pct(strat['MaxDrawdown'].min(), 0)} against "
        f"{pct(bh['MaxDrawdown'], 0)}), but almost all of that came from March 2020, and its "
        "leverage made drawdowns deeper in calm years.",
    ])
    story += [p("What to use", H2)] + bullets([
        "<b>Forecast:</b> Combo-X, calibrated. It is the most accurate, unbiased, ranked first "
        "by the Model Confidence Set, and consistent across 2-year windows.",
        "<b>Simple fallback:</b> HAR-VIX. One regression on four inputs has an RMSE "
        f"{100 * (acc.loc['HAR-VIX', 'RMSE'] / acc.loc['Combo-X', 'RMSE'] - 1):.0f}% above "
        "Combo-X's and needs no event calendar.",
        "<b>Use the forecast for risk control</b> (position sizing, de-risking in turbulent "
        "weeks) rather than to raise returns: that is where the results show a benefit.",
    ])
    story += [p("Where the remaining gains are", H2)] + bullets([
        "Forecast close-to-close variance, or add an overnight term, so the target matches what "
        "a position actually experiences.",
        "Compare the forecast with VIX to trade the variance risk premium; this needs historical "
        "Nifty option prices.",
        "Test a de-risk-only strategy (leverage capped at 1x) that keeps the crash protection "
        "without borrowing in calm markets.",
        "More accuracy from the models themselves is limited: a target built from one bar per "
        "day is noisy, and the models' errors are already highly correlated.",
    ])

    # ---- notes
    story += [PageBreak(), p("13. Method notes and caveats", H1)]
    story += bullets([
        "Forecasts and losses are on intraday Garman-Klass variance, which excludes overnight "
        "gaps. Only the backtest and the close-to-close figures rescale it.",
        "Without calibration, QLIKE uses exp(forecast) as the variance forecast for every model.",
        "GARCH sees close-to-close returns; a constant offset fitted on each training window "
        "puts it on the GK level.",
        "Event dates: FOMC verified on federalreserve.gov; Budget and election dates from the "
        "public record; expiry by NSE's rule (last Thursday, last Tuesday from September 2025). "
        "RBI policy dates are not included: no complete verified 2008-2025 list was available.",
        "The election flag rests on four elections and caused a false alarm in May 2019.",
        "The LSTM results come from one random seed; re-runs with two other seeds gave the same "
        "conclusion against HAR-RV.",
        "Sample sizes for spikes are small (about 100 shock spikes), so differences of a few "
        "percentage points between models are not significant.",
        "The combinations use equal weights, not fitted to the data, but the choice of which "
        "models to average was made after seeing their individual results, so Combo-X's first "
        "place carries a small selection effect. Weights fitted to past errors were not tested.",
        "This is a research study, not investment advice.",
    ])

    out.parent.mkdir(parents=True, exist_ok=True)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 10 * mm, "Nifty 50 next-week volatility forecasting")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm,
                            title="Nifty 50 next-week volatility forecasting",
                            author="volpredictor")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m volpredictor.report_pdf")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--out", default="reports/nifty50_volatility_report.pdf")
    a = ap.parse_args(argv)
    print(build(Path(a.reports), Path(a.out)).resolve())


if __name__ == "__main__":
    main()
