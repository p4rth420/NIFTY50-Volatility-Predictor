"""Download daily Nifty 50 OHLC from Yahoo Finance and clean it."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

TICKER = "^NSEI"
VIX_TICKER = "^INDIAVIX"
CACHE_DIR = Path(__file__).resolve().parent / "cache"
OHLC = ["Open", "High", "Low", "Close"]


def download_ohlc(
    ticker: str = TICKER,
    start: str = "2007-09-01",
    end: str | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Daily OHLC for `ticker`, cached per calendar day under volpredictor/cache/."""
    return clean_ohlc(_download_raw(ticker, start, end, refresh))


def download_vix(ticker: str = VIX_TICKER, start: str = "2007-09-01", end: str | None = None,
                 refresh: bool = False) -> pd.Series:
    """India VIX daily close (annualised implied vol in percent of Nifty options, ~30 days)."""
    raw = _download_raw(ticker, start, end, refresh)
    close = raw["Close"].astype(float).dropna()
    close = close[close > 0]
    idx = pd.to_datetime(close.index)
    close.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return close[~close.index.duplicated(keep="last")].sort_index().rename("vix")


def _download_raw(ticker, start, end, refresh) -> pd.DataFrame:
    CACHE_DIR.mkdir(exist_ok=True)
    stamp = end or dt.date.today().isoformat()
    path = CACHE_DIR / f"{ticker.lstrip('^')}_{start}_{stamp}.csv"
    if path.exists() and not refresh:
        raw = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        import yfinance as yf

        raw = yf.download(
            ticker,
            start=start,
            end=end,
            interval="1d",
            auto_adjust=False,
            actions=False,
            progress=False,
            multi_level_index=False,
        )
        if raw is None or raw.empty:
            raise RuntimeError(f"Yahoo Finance returned no data for {ticker}")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw[OHLC]
        raw = drop_partial_session(raw)
        raw.to_csv(path)
    return raw


def drop_partial_session(df: pd.DataFrame, close_ist: dt.time = dt.time(15, 45)) -> pd.DataFrame:
    """Drop today's bar while NSE is still trading: its High/Low/Close are not final."""
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
    if len(df) and pd.Timestamp(df.index[-1]).date() == now.date() and now.time() < close_ist:
        return df.iloc[:-1]
    return df


def clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Drop bad rows so the Garman-Klass variance is defined and positive.

    - missing or non-positive prices are dropped;
    - High/Low are widened to contain Open and Close (Yahoo has a few such prints);
    - days with High == Low (holiday placeholders, frozen prints) are dropped,
      because their GK variance is 0 and its log is undefined.
    """
    out = df[OHLC].astype(float).dropna()
    out = out[(out > 0).all(axis=1)]
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out["High"] = out[OHLC].max(axis=1)
    out["Low"] = out[OHLC].min(axis=1)
    out = out[out["High"] > out["Low"]]
    return out
