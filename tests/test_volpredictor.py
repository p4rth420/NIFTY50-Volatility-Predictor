"""Tests for the volatility study. Synthetic data only: no network access."""

import numpy as np
import pandas as pd
import pytest

from volpredictor import backtest as bt
from volpredictor.data import clean_ohlc
from volpredictor.evaluate import diebold_mariano, mincer_zarnowitz, qlike, rmse
from volpredictor.features import build_dataset, gk_variance
from volpredictor.models import HAR, Naive, train_positions, walk_forward


def synthetic_ohlc(n=900, seed=0):
    """Random walk whose daily vol follows a persistent log-AR(1)."""
    rng = np.random.default_rng(seed)
    logv = np.empty(n)
    logv[0] = np.log(0.01)
    for t in range(1, n):
        logv[t] = np.log(0.01) * 0.05 + 0.95 * logv[t - 1] + 0.2 * rng.standard_normal()
    vol = np.exp(logv)
    close = 100 * np.exp(np.cumsum(vol * rng.standard_normal(n)))
    open_ = np.r_[100, close[:-1]] * np.exp(0.2 * vol * rng.standard_normal(n))
    high = np.maximum(open_, close) * np.exp(np.abs(vol * rng.standard_normal(n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(vol * rng.standard_normal(n)))
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close}, index=idx)


def test_gk_variance_formula():
    df = pd.DataFrame({"Open": [100.0], "High": [103.0], "Low": [99.0], "Close": [101.0]})
    hl, co = np.log(103 / 99), np.log(101 / 100)
    expected = 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2
    assert gk_variance(df).iloc[0] == pytest.approx(expected)


def test_gk_variance_positive_after_cleaning():
    df = synthetic_ohlc()
    df.iloc[5] = df.iloc[5]["Close"]  # frozen print: O = H = L = C
    df.iloc[6, df.columns.get_loc("High")] = df.iloc[6]["Close"] * 0.99  # high below close
    clean = clean_ohlc(df)
    assert df.index[5] not in clean.index
    assert (gk_variance(clean) > 0).all()


def test_target_and_har_features_alignment():
    ohlc = synthetic_ohlc()
    gk = gk_variance(ohlc).to_numpy()
    ds = build_dataset(ohlc, horizon=5)
    t = ds.index.get_loc(ds.index[100])
    i = ohlc.index.get_loc(ds.index[t])  # same day in the raw data
    row = ds.iloc[t]
    assert row["y"] == pytest.approx(np.log(gk[i + 1 : i + 6].mean()))
    assert row["log_rv_d"] == pytest.approx(np.log(gk[i]))
    assert row["log_rv_w"] == pytest.approx(np.log(gk[i - 4 : i + 1].mean()))
    assert row["log_rv_m"] == pytest.approx(np.log(gk[i - 21 : i + 1].mean()))
    assert ds["y"].iloc[-5:].isna().all() and ds["y"].iloc[:-5].notna().all()


class Spy:
    """Records what the walk-forward hands to fit()."""

    name = "spy"

    def __init__(self):
        self.calls = []

    def fit(self, ds, train_pos, origin):
        self.calls.append((train_pos.max(), origin))

    def predict(self, ds, pos):
        assert pos.min() >= self.calls[-1][1]  # never forecasts before the refit origin
        return np.zeros(len(pos))


def test_walk_forward_never_trains_on_unfinished_targets():
    ds = build_dataset(synthetic_ohlc(), horizon=5)
    spy = Spy()
    out = walk_forward(spy, ds, ds.index[400], refit_every=21, horizon=5)
    assert len(out) == len(ds) - 400
    for last_train, origin in spy.calls:
        assert last_train + 5 <= origin


def test_train_positions_excludes_tail():
    ds = build_dataset(synthetic_ohlc(), horizon=5)
    pos = train_positions(ds, 300, 5)
    assert pos.max() == 295


def test_har_recovers_coefficients():
    ds = build_dataset(synthetic_ohlc(), horizon=5).dropna()
    rng = np.random.default_rng(1)
    b = np.array([-0.5, 0.3, 0.4, 0.2])
    X = np.column_stack([np.ones(len(ds)), ds[["log_rv_d", "log_rv_w", "log_rv_m"]]])
    ds = ds.assign(y=X @ b + 0.01 * rng.standard_normal(len(ds)))
    m = HAR()
    m.fit(ds, np.arange(len(ds)), len(ds) - 1)
    assert m.coef_ == pytest.approx(b, abs=0.05)


def test_naive_is_last_week():
    ds = build_dataset(synthetic_ohlc(), horizon=5)
    pos = np.arange(30, 40)
    assert np.allclose(Naive().predict(ds, pos), ds["log_rv_w"].to_numpy()[pos])


def test_qlike_properties():
    assert qlike(2.0, 2.0) == pytest.approx(0.0)
    assert qlike(2.0, 1.0) > qlike(2.0, 4.0) > 0  # under-prediction costs more
    assert rmse([1.0, 2.0], [1.0, 4.0]) == pytest.approx(np.sqrt(2.0))


def test_diebold_mariano_signs():
    rng = np.random.default_rng(0)
    base = rng.chisquare(1, 2000)
    better = base * 0.7
    r = diebold_mariano(better, base, horizon=5)
    assert r.stat < 0 and r.pvalue < 0.01
    same = diebold_mariano(base + 0.01 * rng.standard_normal(2000), base, horizon=5)
    assert same.pvalue > 0.01


def test_mincer_zarnowitz():
    rng = np.random.default_rng(0)
    f = rng.standard_normal(3000)
    good = mincer_zarnowitz(f + 0.3 * rng.standard_normal(3000), f)
    assert good.a == pytest.approx(0, abs=0.05) and good.b == pytest.approx(1, abs=0.05)
    assert good.pvalue > 0.01
    # forecast that over-reacts: the truth moves half as much, shifted up
    bad = mincer_zarnowitz(0.5 + 0.5 * f + 0.3 * rng.standard_normal(3000), f)
    assert bad.b == pytest.approx(0.5, abs=0.05) and bad.pvalue < 1e-6


def test_period_labels_two_year_windows():
    from volpredictor.periods import period_labels

    idx = pd.to_datetime(["2016-01-04", "2017-12-29", "2018-01-01", "2019-06-01", "2020-03-02"])
    assert period_labels(idx, 2).tolist() == [
        "2016-2017", "2016-2017", "2018-2019", "2018-2019", "2020"]


def test_backtest_metrics():
    r = pd.Series([0.10, -0.50, 0.20, 0.0])
    assert bt.max_drawdown(r) == pytest.approx(-0.5)
    w = bt.vol_target_weights(pd.Series([np.log(0.15**2 / 252), np.log(0.01**2 / 252)]),
                              target_vol=0.15, max_leverage=2.0)
    assert w.tolist() == pytest.approx([1.0, 2.0])
    nxt = pd.Series([0.01, 0.01])
    s = bt.strategy_returns(pd.Series([1.0, 1.0]), nxt, cost_bps=10)
    assert s.tolist() == pytest.approx([0.01 - 0.001, 0.01])


def test_all_models_smoke():
    pytest.importorskip("arch")
    pytest.importorskip("lightgbm")
    pytest.importorskip("torch")
    from volpredictor.models import GARCH, LSTM, LightGBM

    ds = build_dataset(synthetic_ohlc(n=700), horizon=5)
    for m in [GARCH(), LightGBM(n_estimators=50), LSTM(epochs=3)]:
        out = walk_forward(m, ds, ds.index[550], refit_every=100, horizon=5)
        assert out.notna().all() and np.isfinite(out).all(), m.name


def test_monthly_expiry_rule_and_holiday():
    from volpredictor.features import monthly_expiries

    cal = pd.bdate_range("2025-07-01", "2025-10-31")
    cal = cal.drop(pd.Timestamp("2025-08-28"))  # pretend the last Thursday is a holiday
    got = [d.strftime("%Y-%m-%d") for d in monthly_expiries(cal)]
    # Jul: last Thu; Aug: holiday -> previous day; Sep/Oct: last Tuesday (rule from Sep 2025)
    assert got == ["2025-07-31", "2025-08-27", "2025-09-30", "2025-10-28"]


def test_event_flags_next_five_sessions():
    from volpredictor.features import event_flags

    idx = pd.bdate_range("2024-05-20", "2024-06-14")
    ev = pd.DataFrame({"type": ["election", "fomc"],
                       "date": pd.to_datetime(["2024-06-01", "2024-06-12"])})  # Sat, Wed
    f = event_flags(idx, ev, horizon=5)
    # Saturday result -> next session Mon 3 Jun; flagged on the 5 sessions before it
    on = f.index[f["ev_election"] == 1].strftime("%Y-%m-%d").tolist()
    assert on == ["2024-05-27", "2024-05-28", "2024-05-29", "2024-05-30", "2024-05-31"]
    # FOMC shifts one day (after Indian hours) -> Thu 13 Jun; flagged 6 Jun .. 12 Jun
    on = f.index[f["ev_fomc"] == 1].strftime("%Y-%m-%d").tolist()
    assert on[0] == "2024-06-06" and on[-1] == "2024-06-12"


def test_change_diagnostics_separates_echo_from_anticipation():
    from volpredictor.evaluate import change_diagnostics

    rng = np.random.default_rng(0)
    lw = rng.normal(-10, 0.5, 4000)
    month = lw + rng.normal(0, 0.3, 4000)
    y = lw + rng.normal(0, 0.6, 4000)
    echo = change_diagnostics(y, lw, lw, month)  # naive: predicts no change
    oracle = change_diagnostics(y, y, lw, month)
    assert echo["spike_hit_from_normal"] == 0.0
    assert oracle["spike_hit_from_normal"] == 1.0 and oracle["R2_change"] == pytest.approx(1.0)


def test_x_models_use_extra_inputs_and_skip_missing():
    pytest.importorskip("lightgbm")
    from volpredictor.models import LightGBM

    ds = build_dataset(synthetic_ohlc(n=700), horizon=5)
    rng = np.random.default_rng(3)
    ds["iv"] = ds["log_rv_m"] + 0.1 * rng.standard_normal(len(ds))
    ds.iloc[:100, ds.columns.get_loc("iv")] = np.nan  # input that starts late, like VIX
    for m in [HAR(extra=["iv"], name="HAR-X"), LightGBM(n_estimators=50, extra=["iv"])]:
        out = walk_forward(m, ds, ds.index[550], refit_every=100, horizon=5)
        assert np.isfinite(out).all(), m.name
    assert HAR(extra=["iv"]).cols[-1] == "iv"


def test_calibration_uses_only_closed_errors():
    from volpredictor.calibrate import error_stats

    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(5)
    f = pd.Series(rng.normal(-10, 0.5, 400), idx)
    y = f - 0.2 + rng.normal(0, 0.3, 400)  # forecasts 0.2 too high
    mu, s2 = error_stats(f, y, horizon=5, window=504, min_obs=50)
    t = 300
    y_changed = y.copy()
    y_changed.iloc[t - 4 :] += 5.0  # targets not yet closed at t must not matter
    mu2, _ = error_stats(f, y_changed, horizon=5, window=504, min_obs=50)
    assert mu.iloc[t] == pytest.approx(mu2.iloc[t])
    assert mu.iloc[t] == pytest.approx(-0.2, abs=0.06)
    assert np.isnan(mu.iloc[50])  # too few closed errors yet (rows 0..45)


def test_calibrate_fixes_bias_and_lognormal_mean():
    from volpredictor.calibrate import calibrate

    idx = pd.bdate_range("2015-01-01", periods=3000)
    rng = np.random.default_rng(6)
    truth = rng.normal(-10, 0.6, 3000)
    fc = pd.DataFrame({"actual": truth + rng.normal(0, 0.5, 3000)}, index=idx)
    fc["M"] = truth + 0.3  # biased up by 0.3
    log_fc, var_fc, latest = calibrate(fc, ["M"], horizon=5, window=504)
    ok = log_fc["M"].notna()
    assert (fc["actual"] - log_fc["M"])[ok].mean() == pytest.approx(0.0, abs=0.03)
    # variance forecast matches the mean realised variance (no Jensen shortfall)
    ratio = np.exp(fc["actual"][ok]).mean() / var_fc["M"][ok].mean()
    assert ratio == pytest.approx(1.0, abs=0.05)
    assert latest["M"][0] == pytest.approx(-0.3, abs=0.06)


def test_block_bootstrap_indices_are_contiguous_blocks():
    from volpredictor.mcs import block_bootstrap_indices

    idx = block_bootstrap_indices(T=103, block=10, reps=50, seed=1)
    assert idx.shape == (50, 103)
    assert idx.min() >= 0 and idx.max() < 103
    # within each block, indices advance by one (circularly)
    step = (np.diff(idx[:, :10], axis=1)) % 103
    assert (step == 1).all()


def test_mcs_drops_clearly_worse_models_and_keeps_ties():
    from volpredictor.mcs import model_confidence_set

    rng = np.random.default_rng(0)
    T = 1500
    common = rng.standard_normal(T)
    good = 1.0 + 0.5 * common + 0.3 * rng.standard_normal(T)
    wiggle = 0.3 * rng.standard_normal(T)
    losses = pd.DataFrame({
        "good_a": good,
        "good_b": good + wiggle - wiggle.mean(),   # same average loss: a true tie
        "bad": 1.4 + 0.5 * common + 0.3 * rng.standard_normal(T),
        "awful": 2.0 + 0.5 * common + 0.3 * rng.standard_normal(T),
    })
    r = model_confidence_set(losses, alpha=0.10, block=10, reps=1000)
    assert set(r.included) == {"good_a", "good_b"}
    assert r.elimination[:2] == ["awful", "bad"]
    assert r.pvalues.max() == 1.0
    # MCS p-values never fall along the elimination order
    seq = r.pvalues[r.elimination].to_numpy()
    assert (np.diff(seq) >= -1e-12).all()


def test_combinations_are_log_averages(tmp_path):
    from volpredictor.compare import COMBOS, load_forecasts

    idx = pd.bdate_range("2020-01-01", periods=5)
    a = pd.DataFrame({"actual": -9.0, "HAR-RV": -9.1, "HAR-X": -9.0, "LightGBM-X": -9.3,
                      "LSTM-X": -8.7}, index=idx)
    b = pd.DataFrame({"actual": -9.0, "HAR-RV": -9.1, "HAR-VIX": -9.2, "LightGBM-VIX": -9.0,
                      "LSTM-VIX": -9.1}, index=idx)
    for name, df in [("volatility", a), ("volatility_vix", b)]:
        (tmp_path / name).mkdir()
        df.to_csv(tmp_path / name / "forecasts_log_variance.csv")
    fc = load_forecasts(tmp_path)
    assert set(COMBOS) <= set(fc.columns)
    assert np.allclose(fc["Combo-X"], -9.0)
    assert np.allclose(fc["Combo-VIX"], (-9.2 - 9.0 - 9.1) / 3)
    assert list(fc.columns).count("HAR-RV") == 1
