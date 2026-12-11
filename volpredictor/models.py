"""Forecasters for y_t = log(mean GK variance over t+1..t+5), and the walk-forward loop.

Every model has the same interface:
    fit(ds, train_pos, origin)  -- train on rows `train_pos` (all targets known at `origin`)
    predict(ds, pos)            -- forecasts for rows `pos`, using data up to each row only
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import HAR_COLS, SEQ_COLS, TAB_COLS


# --------------------------------------------------------------------------- naive
class Naive:
    """Random walk on weekly RV: next week's variance = the last 5 days' mean GK."""

    name = "Naive"

    def fit(self, ds, train_pos, origin):
        pass

    def predict(self, ds, pos):
        return ds["log_rv_w"].to_numpy()[pos]


# --------------------------------------------------------------------------- HAR
class HAR:
    """Log HAR-RV (Corsi 2009): y = b0 + bd*log RV_d + bw*log RV_w + bm*log RV_m, by OLS.

    With `extra` columns (India VIX, event flags) it is HAR-X: the same regression with
    those inputs added.
    """

    def __init__(self, extra=(), name: str = "HAR-RV"):
        self.cols = HAR_COLS + list(extra)
        self.name = name

    def fit(self, ds, train_pos, origin):
        train_pos = complete_rows(ds, self.cols, train_pos)
        X = _with_const(ds[self.cols].to_numpy()[train_pos])
        y = ds["y"].to_numpy()[train_pos]
        self.coef_, *_ = np.linalg.lstsq(X, y, rcond=None)

    def predict(self, ds, pos):
        return _with_const(ds[self.cols].to_numpy()[pos]) @ self.coef_


def _with_const(X):
    return np.column_stack([np.ones(len(X)), X])


def complete_rows(ds, cols, pos, window: int = 1):
    """Keep positions whose inputs (over the last `window` rows) are all present.
    India VIX starts in March 2008, so the X models skip the months before it."""
    ok = ds[cols].notna().all(axis=1).astype(float)
    if window > 1:
        ok = ok.rolling(window, min_periods=window).min().fillna(0.0)
    pos = np.asarray(pos)
    return pos[ok.to_numpy()[pos] == 1.0]


# --------------------------------------------------------------------------- GARCH
class GARCH:
    """GARCH(1,1) with Student-t errors on daily close-to-close returns.

    The model forecasts h-day-ahead daily variances; the forecast is log of their mean.
    GARCH measures close-to-close variance (overnight gaps included), while the target
    is intraday Garman-Klass variance, so the two differ in level. A constant offset,
    estimated on the training window only, maps one to the other; it does not change
    the GARCH dynamics.
    """

    name = "GARCH"

    def __init__(self, horizon: int = 5, p: int = 1, o: int = 0, q: int = 1, dist: str = "t"):
        self.horizon, self.p, self.o, self.q, self.dist = horizon, p, o, q, dist

    def _model(self, r):
        from arch import arch_model

        return arch_model(r, mean="Constant", vol="GARCH", p=self.p, o=self.o, q=self.q,
                          dist=self.dist, rescale=False)

    def _log_mean_var(self, r, params):
        """Log of the mean h-step variance forecast made at every date of `r` (fixed params)."""
        fc = self._model(r).fix(params).forecast(horizon=self.horizon, start=0, reindex=False)
        return np.log(fc.variance.mean(axis=1).to_numpy() / 1e4)  # returns are in percent

    def fit(self, ds, train_pos, origin):
        r = ds["ret_d"].iloc[: origin + 1] * 100.0  # returns known at the origin
        res = self._model(r).fit(disp="off", options={"maxiter": 500})
        self.params_ = res.params
        in_sample = self._log_mean_var(r, self.params_)
        y = ds["y"].to_numpy()
        self.offset_ = float(np.mean(y[train_pos] - in_sample[train_pos]))

    def predict(self, ds, pos):
        last = int(np.max(pos))
        r = ds["ret_d"].iloc[: last + 1] * 100.0  # each forecast filters data up to its own row
        return self._log_mean_var(r, self.params_)[pos] + self.offset_


# --------------------------------------------------------------------------- LightGBM
class LightGBM:
    """Gradient-boosted trees on the HAR terms plus daily/weekly returns (leverage effect),
    plus any `extra` inputs (LightGBM-X)."""

    def __init__(self, n_estimators: int = 400, seed: int = 0, extra=(), name: str = "LightGBM",
                 **params):
        self.cols = TAB_COLS + list(extra)
        self.name = name
        self.n_estimators = n_estimators
        self.params = dict(
            objective="regression", learning_rate=0.02, num_leaves=15, min_data_in_leaf=50,
            bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, lambda_l2=1.0,
            seed=seed, deterministic=True, verbose=-1,
        )
        self.params.update(params)

    def fit(self, ds, train_pos, origin):
        import lightgbm as lgb

        train_pos = complete_rows(ds, self.cols, train_pos)
        data = lgb.Dataset(ds[self.cols].to_numpy()[train_pos], ds["y"].to_numpy()[train_pos],
                           feature_name=self.cols)
        self.model_ = lgb.train(self.params, data, num_boost_round=self.n_estimators)

    def predict(self, ds, pos):
        return self.model_.predict(ds[self.cols].to_numpy()[pos])


# --------------------------------------------------------------------------- LSTM
class LSTM:
    """One-layer LSTM over the last `seq_len` days of [log RV_d, log RV_w, log RV_m, return]
    (plus any `extra` inputs, for LSTM-X).

    Trained with Adam on MSE of the standardised target, early-stopped on the latest
    `val_frac` of the training window (with a `horizon`-row purge gap so overlapping
    targets do not leak into validation).
    """

    def __init__(self, horizon: int = 5, seq_len: int = 22, hidden: int = 32, epochs: int = 60,
                 lr: float = 1e-3, batch: int = 64, patience: int = 8, val_frac: float = 0.15,
                 dropout: float = 0.1, seed: int = 0, extra=(), name: str = "LSTM"):
        self.cols = SEQ_COLS + list(extra)
        self.name = name
        self.horizon, self.seq_len, self.hidden, self.epochs = horizon, seq_len, hidden, epochs
        self.lr, self.batch, self.patience, self.val_frac = lr, batch, patience, val_frac
        self.dropout, self.seed = dropout, seed

    def _windows(self, X, pos):
        idx = np.asarray(pos)[:, None] + np.arange(-self.seq_len + 1, 1)[None, :]
        return X[idx]

    def fit(self, ds, train_pos, origin):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        train_pos = complete_rows(ds, self.cols, train_pos, window=self.seq_len)

        raw = ds[self.cols].to_numpy(dtype=np.float64)
        self.x_mu_ = np.nanmean(raw[: origin + 1], axis=0)
        self.x_sd_ = np.nanstd(raw[: origin + 1], axis=0) + 1e-12
        X = ((raw - self.x_mu_) / self.x_sd_).astype(np.float32)
        y = ds["y"].to_numpy()[train_pos]
        self.y_mu_, self.y_sd_ = y.mean(), y.std() + 1e-12
        y = ((y - self.y_mu_) / self.y_sd_).astype(np.float32)

        n_val = max(int(len(train_pos) * self.val_frac), 50)
        fit_end = len(train_pos) - n_val - self.horizon
        xs = torch.from_numpy(self._windows(X, train_pos))
        ys = torch.from_numpy(y)
        x_tr, y_tr = xs[:fit_end], ys[:fit_end]
        x_va, y_va = xs[-n_val:], ys[-n_val:]

        self.net_ = _LSTMNet(len(self.cols), self.hidden, self.dropout)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=1e-5)
        loss_fn = nn.MSELoss()
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            self.net_.train()
            order = torch.randperm(len(x_tr), generator=gen)
            for i in range(0, len(order), self.batch):
                b = order[i : i + self.batch]
                opt.zero_grad()
                loss = loss_fn(self.net_(x_tr[b]), y_tr[b])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                val = loss_fn(self.net_(x_va), y_va).item()
            if val < best - 1e-5:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net_.load_state_dict(best_state)

    def predict(self, ds, pos):
        import torch

        raw = ds[self.cols].to_numpy(dtype=np.float64)
        X = ((raw - self.x_mu_) / self.x_sd_).astype(np.float32)
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.from_numpy(self._windows(X, pos))).numpy()
        return out * self.y_sd_ + self.y_mu_


def _LSTMNet(n_in, hidden, dropout):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1, :])).squeeze(-1)

    return Net()


# --------------------------------------------------------------------------- walk-forward
def train_positions(ds: pd.DataFrame, origin: int, horizon: int) -> np.ndarray:
    """Rows whose whole target window has closed by `origin`: s + horizon <= origin."""
    pos = np.arange(0, max(origin - horizon + 1, 0))
    return pos[ds["y"].notna().to_numpy()[pos]]


def walk_forward(model, ds: pd.DataFrame, test_start, refit_every: int, horizon: int,
                 log=None) -> pd.Series:
    """Expanding-window, out-of-sample forecasts for every row dated >= test_start.

    The model is refit every `refit_every` rows. At a refit origin p it trains only on
    rows s with s + horizon <= p, so no target overlapping the forecast period is used.
    """
    test_pos = np.flatnonzero(ds.index >= pd.Timestamp(test_start))
    preds = np.full(len(ds), np.nan)
    blocks = range(0, len(test_pos), refit_every)
    for i, k in enumerate(blocks):
        block = test_pos[k : k + refit_every]
        origin = int(block[0])
        model.fit(ds, train_positions(ds, origin, horizon), origin)
        preds[block] = model.predict(ds, block)
        if log and (i % 10 == 0 or i == len(blocks) - 1):
            log(f"  {model.name}: refit {i + 1}/{len(blocks)} at {ds.index[origin].date()}")
    return pd.Series(preds[test_pos], index=ds.index[test_pos], name=model.name)


def live_forecast(model, ds: pd.DataFrame, horizon: int) -> float:
    """Refit on everything known at the last row and forecast the next `horizon` days."""
    origin = len(ds) - 1
    model.fit(ds, train_positions(ds, origin, horizon), origin)
    return float(model.predict(ds, np.array([origin]))[0])
