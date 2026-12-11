"""Garman-Klass variance, HAR (1/5/22-day) features and the 5-day-ahead target."""

from __future__ import annotations

import numpy as np
import pandas as pd

HAR_COLS = ["log_rv_d", "log_rv_w", "log_rv_m"]
# LightGBM sees the HAR terms plus return information (leverage effect).
TAB_COLS = HAR_COLS + ["ret_d", "ret_w", "ret_neg"]
# LSTM reads a 22-day sequence of these per-day inputs.
SEQ_COLS = ["log_rv_d", "log_rv_w", "log_rv_m", "ret_d"]

K_GK = 2.0 * np.log(2.0) - 1.0


def gk_variance(ohlc: pd.DataFrame) -> pd.Series:
    """Daily Garman-Klass variance: 0.5*ln(H/L)^2 - (2ln2 - 1)*ln(C/O)^2."""
    hl = np.log(ohlc["High"] / ohlc["Low"])
    co = np.log(ohlc["Close"] / ohlc["Open"])
    return (0.5 * hl**2 - K_GK * co**2).rename("gk")


def build_dataset(ohlc: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """One row per trading day t, using only information known at the close of t.

    Features (HAR):
        rv_d = GK_t, rv_w = mean(GK_{t-4..t}), rv_m = mean(GK_{t-21..t}), all in logs.
    Target:
        y_t = log( mean(GK_{t+1..t+h}) )     (h = 5: next week's realised variance)
    The last `horizon` rows have no target yet; they are kept for live forecasts.
    """
    gk = gk_variance(ohlc)
    close = ohlc["Close"]
    logret = np.log(close).diff()

    ds = pd.DataFrame(index=ohlc.index)
    ds["gk"] = gk
    ds["rv_d"] = gk
    ds["rv_w"] = gk.rolling(5).mean()
    ds["rv_m"] = gk.rolling(22).mean()
    ds["log_rv_d"] = np.log(ds["rv_d"])
    ds["log_rv_w"] = np.log(ds["rv_w"])
    ds["log_rv_m"] = np.log(ds["rv_m"])
    ds["ret_d"] = logret
    ds["ret_w"] = logret.rolling(5).sum()
    ds["ret_neg"] = logret.clip(upper=0.0)

    future_mean = gk.rolling(horizon).mean().shift(-horizon)  # mean of GK_{t+1..t+h}
    ds["rv_target"] = future_mean
    ds["y"] = np.log(future_mean)
    # Simple close-to-close return earned from close t to close t+1 (for the backtest).
    ds["next_ret"] = close.pct_change().shift(-1)

    feature_cols = sorted(set(TAB_COLS) | set(SEQ_COLS))
    return ds.dropna(subset=feature_cols)


# --------------------------------------------------------------------------- exogenous inputs
EVENTS_CSV = __import__("pathlib").Path(__file__).resolve().parent / "events" / "events.csv"
IV_COLS = ["log_iv", "d_log_iv"]
# Calendar days to shift an event to the session where Nifty first trades on it.
EVENT_SHIFT_DAYS = {"fomc": 1}  # statement lands after Indian market hours
TUESDAY_EXPIRY_FROM = pd.Timestamp("2025-09-01")  # NSE moved monthly expiry Thu -> Tue


def load_events(path=EVENTS_CSV) -> pd.DataFrame:
    ev = pd.read_csv(path, parse_dates=["date"], comment="#")
    ev["type"] = ev["type"].str.strip().str.lower()
    return ev


def monthly_expiries(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Nifty monthly F&O expiry: last Thursday of the month (last Tuesday from Sep 2025),
    moved to the previous trading day when that is a holiday."""
    out = []
    for month in pd.period_range(calendar[0], calendar[-1], freq="M"):
        days = pd.date_range(month.start_time, month.end_time.normalize(), freq="D")
        weekday = 1 if month.start_time >= TUESDAY_EXPIRY_FROM else 3
        target = days[days.day_of_week == weekday][-1]
        pos = calendar.searchsorted(target, side="right") - 1
        if pos >= 0 and calendar[pos].to_period("M") == month:
            out.append(calendar[pos])
    return pd.DatetimeIndex(out)


def event_flags(index: pd.DatetimeIndex, events: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """ev_<type>[t] = 1 if an event of that type falls on one of the next `horizon` trading
    days after t. Dates past the end of the data use business days as the calendar."""
    future = pd.bdate_range(index[-1] + pd.Timedelta(days=1), periods=3 * horizon)
    cal = index.append(future)
    flags = {}
    groups = {t: g["date"] for t, g in events.groupby("type")}
    groups["expiry"] = pd.Series(monthly_expiries(cal))
    for etype, dates in groups.items():
        dates = pd.to_datetime(dates) + pd.Timedelta(days=EVENT_SHIFT_DAYS.get(etype, 0))
        # an event on a non-trading day counts on the next session (expiry is already a session)
        pos = np.unique(cal.searchsorted(dates, side="left"))
        pos = pos[pos < len(cal)]
        f = np.zeros(len(index))
        for p in pos:
            f[max(p - horizon, 0) : min(p, len(index))] = 1.0  # rows p-h .. p-1
        flags[f"ev_{etype}"] = f
    return pd.DataFrame(flags, index=index)[sorted(flags)]


def add_exogenous(ds: pd.DataFrame, vix: pd.Series, events: pd.DataFrame,
                  horizon: int = 5) -> tuple[pd.DataFrame, list[str]]:
    """Add India VIX and scheduled-event inputs; return the dataset and the new column names.

    log_iv   = log of VIX-implied daily variance, (VIX/100)^2 / 252: same scale as log RV.
    d_log_iv = change in log_iv over the last 5 days (fear rising or easing).
    VIX is the close of day t, known at the close like everything else in row t.
    """
    ds = ds.copy()
    v = vix.reindex(ds.index).ffill(limit=2)
    ds["log_iv"] = np.log((v / 100.0) ** 2 / 252.0)
    ds["d_log_iv"] = ds["log_iv"] - ds["log_iv"].shift(5)
    flags = event_flags(ds.index, events, horizon)
    ds = ds.join(flags)
    return ds, IV_COLS + list(flags.columns)
