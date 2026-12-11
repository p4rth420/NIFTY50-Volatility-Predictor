# Nifty 50 next-week volatility predictor

Forecasts next week's realised volatility of the Nifty 50 with eight models, three VIX-only variants and two forecast averages. Compares them on forecast accuracy, bias, spike anticipation, a Model Confidence Set, and how well each one runs a volatility-targeting strategy.

**Full results:** [reports/nifty50_volatility_report.pdf](reports/nifty50_volatility_report.pdf)

## Results in brief

Out of sample, January 2016 to December 2026, 2,690 weekly-horizon forecasts (log variance RMSE and QLIKE; lower is better):

| Model | RMSE | QLIKE | Note |
| --- | --- | --- | --- |
| Naive | 0.650 | 0.269 | |
| HAR-RV (benchmark) | 0.574 | 0.216 | |
| GARCH | 0.612 | 0.228 | |
| LightGBM | 0.564 | 0.207 | |
| LSTM | 0.555 | 0.196 | |
| HAR-VIX | 0.530 | 0.186 | |
| HAR-X (VIX + events) | 0.519 | 0.173 | |
| **Combo-X** (average of HAR-X, LightGBM-X, LSTM-X) | **0.514** | **0.167** | Best; only forecast that significantly beats HAR-VIX |

- **India VIX is the input that matters.** The 90% Model Confidence Set keeps the VIX-based models and drops HAR-RV, GARCH, Naive and LightGBM without VIX.
- **Machine learning does not beat a linear HAR given the same inputs**; averaging the three models does, slightly, because their biases offset.
- **Better forecasts did not improve the vol-targeting strategy**: Sharpe 0.70-0.79 for every model against 0.77 for buy and hold. The drawdown advantage comes almost entirely from March 2020.

## What it predicts

For each trading day *t*, using daily OHLC from Yahoo Finance (`^NSEI`):

- **Garman-Klass variance**: `GK_t = 0.5·ln(H/L)² − (2ln2 − 1)·ln(C/O)²`
- **Target**: `y_t = log( mean(GK_{t+1}, …, GK_{t+5}) )`, the log of next week's average daily variance
- **HAR inputs**: `RV_d = GK_t`, `RV_w` = mean of the last 5 days, `RV_m` = mean of the last 22 days (all in logs)
- **Forward-looking inputs** (the X models only):
  - India VIX (`^INDIAVIX`, from March 2008) as `log_iv = log((VIX/100)² / 252)`, on the same daily-variance scale as `log RV`, and its 5-day change `d_log_iv`
  - Event flags `ev_<type>` = 1 if a scheduled event falls in the next 5 trading days: Union Budget, Lok Sabha election results, US FOMC decisions (see [volpredictor/events/README.md](volpredictor/events/README.md)), and monthly F&O expiry (last Thursday, last Tuesday from September 2025, previous session if a holiday)

## Models

| Model | How it forecasts `y_t` |
| --- | --- |
| Naive | `log RV_w`: next week looks like last week |
| HAR-RV | OLS of `y` on `log RV_d`, `log RV_w`, `log RV_m` (benchmark) |
| GARCH | GARCH(1,1), Student-t, on daily returns; log of the mean 1–5-day variance forecast, plus a constant offset fitted on the training window (GARCH sees close-to-close variance, the target is intraday GK) |
| LightGBM | Gradient-boosted trees on the three HAR terms plus daily return, weekly return and negative return |
| LSTM | One-layer LSTM over the last 22 days of the HAR terms and return; early stopping on the latest 15% of the training window |
| HAR-X, LightGBM-X, LSTM-X | The same three models with the India VIX and event inputs added. Training starts when VIX does (March 2008) |

All forecasts are out of sample, from an expanding window. HAR, GARCH and LightGBM (and their X versions) refit every 21 trading days, the LSTMs every 126. At each refit, training uses only rows whose 5-day target window has already closed, so overlapping targets never leak.

## Evaluation

- **RMSE** on log variance, **QLIKE** (`rv/h − ln(rv/h) − 1`) on the variance level, and out-of-sample R² on log variance
- **Diebold-Mariano** test of each model against HAR-RV, for both losses: Newey-West variance (lag ≥ 4 because 5-day targets overlap), Harvey-Leybourne-Newbold correction, Student-t p-values. A negative statistic means the model's loss is lower than HAR's.
- **Diebold-Mariano, X versus base**: each X model against the model it extends, which isolates what VIX and the events add.
- **Mincer-Zarnowitz**: `actual = a + b·forecast`, with Newey-West standard errors and a joint Wald test of a = 0, b = 1.
- **Anticipating changes**: whether the forecast predicts next week's change from last week, not just its level. Reports R² of the change, direction hit rate, and the hit rate on spikes (log variance up more than 0.5), split into spikes from a calm week (partly mean reversion) and spikes from a normal or high week (real shocks).
- **By period**: every measure above, scored separately in 2-year windows (`--period-years`), with a forecast chart for the latest window.
- **Calibration** (`--calibrate`, optional): two out-of-sample steps for every model. (1) Bias fix: add the average forecast error of the last 504 trading days (`--calibrate-window`) whose targets have closed. (2) Variance conversion: the variance forecast is `exp(f + s²/2)`, with `s²` the variance of those errors, because `exp()` of a log forecast falls below the mean variance and QLIKE punishes forecasts that are too low. Squared error, Mincer-Zarnowitz and the change tests use the bias-fixed log forecast; QLIKE, the backtest and the charts use the variance forecast. Scoring starts once 126 errors are available (July 2016).
- **Backtest**: each model drives a volatility-targeting position in the index, `w = min(15% / forecast vol, 2)`, rebalanced daily with 2 bp per unit of turnover. Reports Sharpe ratio, maximum drawdown, CAGR, volatility, Calmar ratio and average leverage, against buy and hold.

## Run

```powershell
python -m venv C:\venvs\volpredictor
C:\venvs\volpredictor\Scripts\python -m pip install -r requirements.txt
C:\venvs\volpredictor\Scripts\python -m volpredictor
```

Useful options: `--test-start 2016-01-01`, `--models har garch`, `--refit-every 21`, `--target-vol 0.15`, `--max-leverage 2`, `--cost-bps 2`, `--rf 0.065`, `--quick` (fewer LSTM epochs), `--refresh` (re-download), `--period-years 2`, `--from-forecasts` (re-score saved forecasts without refitting), `--forecasts-dir DIR` (where to read them from), `--calibrate`, `--x-inputs all|vix|events`.

Calibrated results from saved forecasts, without refitting:

```powershell
C:\venvs\volpredictor\Scripts\python -m volpredictor --from-forecasts --forecasts-dir reports/volatility --out reports/volatility_calibrated --calibrate
```

Results go to `reports/volatility/`: `metrics.csv`, `mincer_zarnowitz.csv`, `diebold_mariano.csv`, `diebold_mariano_x_vs_base.csv`, `spike_anticipation.csv`, `by_period_2y.csv`, `backtest.csv`, `next_week_forecast.csv`, `forecasts_log_variance.csv`, `strategy_daily_returns.csv`, `forecasts.png`, `forecasts_<latest period>.png` and `backtest.png`.

Tests (synthetic data, no network): `C:\venvs\volpredictor\Scripts\python -m pytest tests/test_volpredictor.py`

## Forecast combinations and Model Confidence Set

```
python -m volpredictor.compare            # needs reports/volatility and reports/volatility_vix
```

Reads the saved forecasts (no refitting) and adds two equal-weight combinations, averaged
in log variance: `Combo-X` = HAR-X, LightGBM-X, LSTM-X and `Combo-VIX` = the three VIX-only
models. It then runs Hansen, Lunde and Nason's Model Confidence Set (`mcs.py`: T_max
statistic, circular moving-block bootstrap, 20-day blocks, 5,000 draws) on squared error and
QLIKE, for raw and calibrated forecasts, with a block-length check (10, 20, 40). A model is
in the 90% set when its MCS p-value is at least 0.10. Output goes to `reports/compare/`.

## PDF report

```powershell
C:\venvs\volpredictor\Scripts\python -m volpredictor.report_pdf
```

Builds `reports/nifty50_volatility_report.pdf` from the result folders (`reports/volatility`, `reports/volatility_vix`, their `_calibrated` versions and `reports/compare`). Every number is read from those files. The VIX-only results come from `--x-inputs vix --out reports/volatility_vix`.

## Layout

```
volpredictor/        data, features, models, evaluation, backtest, calibration, MCS, report
volpredictor/events/ event calendar (Budget, elections, FOMC) and its sources
tests/               unit tests on synthetic data
reports/             saved results and the PDF report
```

Market data is downloaded from Yahoo Finance on first run and cached in `volpredictor/cache/`, which is not committed.

## Caveats

- GK uses the trading session only, so it misses overnight gaps; annualised GK volatility sits below close-to-close volatility. For position sizing only, forecasts are multiplied by one constant, the ratio of close-to-close to GK variance before the test period, so the 15% target refers to the volatility the strategy actually earns. `--no-scale-to-close` turns this off. Forecast losses and DM tests always use the raw GK target.
- QLIKE uses `exp(forecast)` as the variance forecast, with no log-normal bias correction, for every model alike.
- The Sharpe ratio uses a 0% risk-free rate unless `--rf` is given.
- The election flag rests on four events (2009, 2014, 2019, 2024), so its effect is estimated from very few weeks.
- RBI policy dates are not in the event calendar: no complete, verified 2008–2025 list was available. See [volpredictor/events/README.md](volpredictor/events/README.md) to add them.
- Not investment advice.
