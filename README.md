# DemandIQ: retail demand forecasting

[![CI](https://github.com/Mayank270704/DemandIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/Mayank270704/DemandIQ/actions/workflows/ci.yml)

DemandIQ forecasts daily unit sales 30 days ahead for every store-item pair in a retail chain (10 stores x 50 items = 500 series). One global LightGBM model, built on leakage-safe features and tested with a rolling-origin backtest, is compared with six simple baselines, then served through a FastAPI endpoint and a Streamlit dashboard.

**Headline result.** On the untouched test period (2017-10-01 .. 2017-12-31), evaluated once, the final LightGBM has a **WAPE of 10.47%** over days 1-30, against **16.36%** for the baseline chosen on validation (Weekday mean, last 4 weeks): **5.89 WAPE points better, 36.0% relative**. The best baseline on test was a different one, Same day last year, at 15.02%; LightGBM beats that too.

Tech stack: Python, pandas, NumPy, LightGBM, FastAPI, Streamlit, pytest, matplotlib.

## Contents

- [The problem](#the-problem)
- [The data](#the-data)
- [Approach](#approach)
- [Results](#results)
- [Key figures](#key-figures)
- [How to run](#how-to-run)
- [Project structure](#project-structure)
- [Limitations and next steps](#limitations-and-next-steps)

## The problem

A retailer has to decide, every week, how much of each item to order for each store. Order too little and shelves go empty (lost sales); order too much and money sits in stock that may expire or need discounting. Those decisions rest on a demand forecast.

The task here: at a forecast date (the *origin*), using only sales known up to that day, predict daily unit sales for each of the next 30 days for every store-item series. Accuracy is measured as WAPE (weighted absolute percentage error): total absolute error divided by total actual sales, so "WAPE 10%" means the forecasts were off by 10% of the volume sold.

## The data

Kaggle's [Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only), file `train.csv`: daily unit sales per store and item. The file is not in this repository (see [How to run](#how-to-run)).

| Check (from `reports/eda_summary.md`) | Value |
|---|---|
| Rows | 913,000 |
| Stores / items / store-item series | 10 / 50 / 500 |
| Date range | 2013-01-01 to 2017-12-31 |
| Duplicate (date, store, item) rows | 0 |
| Missing values | 0 |
| Negative sales | 0 |
| Zero-sales days | 1 |
| Series with missing dates | 0 |

Key patterns:

- **Weekly cycle:** Sunday is the strongest day at 1.19x an average day; Monday the weakest at 0.79x.
- **Yearly cycle:** July peaks at 1.28x the average month; January is lowest at 0.68x.
- **Trend:** year-over-year growth of +15.0% (2014), +4.4% (2015), +8.6% (2016) and +3.6% (2017).
- **Scale:** the largest store sells 1.8x the smallest; the best-selling item sells 4.8x the slowest; average daily sales per series range from 12.7 to 112.6 units (median 50.0).
- **Structure:** an item's share of a store's sales varies by only 0.3% (mean coefficient of variation) across stores, so demand is close to *store effect x item effect x calendar*. That is why one global model across all series is a good fit.

## Approach

### Time split

Time series must never be shuffled. The data is split by date (`src/demandiq/split.py`):

| Part | Dates | Used for |
|---|---|---|
| Train | up to 2017-06-30 | fitting models |
| Validation | 2017-07-01 .. 2017-09-30 | comparing models and choosing the final one |
| Test | 2017-10-01 .. 2017-12-31 | one final evaluation, after the choice was fixed |

### Rolling-origin backtest and WAPE

Instead of one forecast, models are scored from several weekly origins (`src/demandiq/backtest.py`). Validation uses 9 weekly origins from 2017-06-30 to 2017-08-25, each forecasting 30 days for all 500 series. Errors are pooled across all origins, series and days, and reported for days 1-7, 1-14 and 1-30.

WAPE is the headline metric (`src/demandiq/metrics.py`) because it is scale-free, stays stable when some days have zero sales, and is easy to explain in business terms. MAE, RMSE, sMAPE (the original Kaggle metric) and bias (total forecast vs total actual; positive means over-forecasting) are also reported.

### Baselines

Six simple forecasters (`src/demandiq/baselines.py`) set the bar a model has to beat:

- **Naive (last day):** repeat the last observed day.
- **Moving average, 28 days:** flat forecast at the mean of the last 28 days.
- **Seasonal naive, weekly:** repeat the last week.
- **Weekday mean, last 4 weeks:** for each future day, average the same weekday over the last 4 weeks. Best on validation.
- **Same day last year:** sales on the same weekday one year earlier.
- **Last year x recent growth:** same day last year, scaled by recent year-over-year growth.

### Model: direct multi-horizon LightGBM

For an origin `o`, a series `s` (store, item) and a horizon `h` from 1 to 30, the model predicts sales on the target date `o + h`. Each training row is one (origin, series, horizon) combination, built at many weekly origins. **One global LightGBM** covers all stores, items and horizons, with `h` as a feature. This is *direct* forecasting: no recursion and no predictions fed back in as inputs.

Features (`src/demandiq/features.py`):

| Group | Features |
|---|---|
| Series identity (categorical) | `store`, `item` |
| Horizon | `h` |
| Calendar of the target date | `day_of_week`, `month`, `day_of_year`, `is_weekend` |
| Recent level at the origin | `mean_7`, `mean_28`, `mean_91` (mean sales over the last 7, 28, 91 days) |
| Recent weekly shape | `weekday_mean_4w` (same weekday as the target, over the last 4 weeks) |
| Last year | `ly_sales` (same weekday one year before the target), `ly_mean_7` (7-day mean around that date) |
| Trend and seasonality | `yoy_growth` (last 28 days vs the same 28 days a year earlier), `ly_seasonal_ratio` (`ly_sales` relative to last year's 28-day level at the origin), `level_x_shape` (`mean_28` x `ly_seasonal_ratio`) |

The final model uses the raw sales as the target with a Poisson objective (suited to non-negative counts). A second set-up, predicting the ratio of sales to `mean_28` with an L2 objective, was also trained (`src/demandiq/lgbm_model.py`).

### No leakage, by construction and by test

- **Every feature uses only sales on or before the origin.** Calendar features describe the target date, which is known in advance; the last-year features look back a year from the target date, which still lands on or before the origin for every horizon used here.
- **Enforced by a test.** `tests/test_features.py` builds features at an origin, then overwrites every sale after the origin with 9999 and rebuilds them. The features must be identical; only the target may change.
- **Enforced in evaluation.** The backtest hands each forecaster (baselines and LightGBM alike) only the history up to its origin, and LightGBM is wrapped as an ordinary forecaster scored by the same `backtest()` as the baselines.

### Training, early stopping and model selection

From `reports/lgbm_v1.md`: training uses 166 weekly origins (2014-04-01 .. 2017-05-30), so the last training target is 2017-06-29. To choose the number of boosting rounds, the model is fit on the first 149 origins and early-stopped on the last 13 (2017-03-07 .. 2017-05-30); the 4 origins in between are dropped so the two sets share no target dates. Each variant is then refit on all training origins with its best number of rounds.

Three variants were compared on validation WAPE over days 1-30 (`models/final_choice.json`, `reports/lgbm_v1.md`): raw/Poisson with learning rate 0.05 (9.49%), raw/Poisson with learning rate 0.1 (9.51%), and ratio/L2 (9.54%). The selection rule (lowest validation WAPE, days 1-30) and the choice were written to `models/final_choice.json` **before** the test period was evaluated. The chosen model was then refit with the same 2980 rounds on 179 weekly origins (2014-04-01 .. 2017-08-29, every target on or before 2017-09-30) and scored once on the test period: 9 weekly origins from 2017-09-30 to 2017-11-25, with targets from 2017-10-01 to 2017-12-25. Nothing was changed after the test numbers were seen.

## Results

WAPE, lower is better. Validation: 9 weekly origins, 2017-06-30 .. 2017-08-25. Test: 9 weekly origins, 2017-09-30 .. 2017-11-25, evaluated once. Every forecast covers 30 days for 500 series. Sources: `reports/baselines.md`, `reports/lgbm_v1.md`, `reports/test_results.md`.

| Model | Validation, days 1-30 | Test, days 1-7 | Test, days 1-14 | Test, days 1-30 | Test bias, days 1-30 |
|---|---|---|---|---|---|
| **LightGBM final (raw, Poisson)** | **9.5%** | **10.3%** | **10.3%** | **10.5%** | **-0.4%** |
| Same day last year | 13.5% | 14.7% | 14.8% | 15.0% | -4.1% |
| Last year x recent growth | 13.7% | 14.9% | 15.0% | 15.2% | -0.3% |
| Weekday mean, last 4 weeks (best baseline on validation) | 13.1% | 12.7% | 13.9% | 16.4% | +5.3% |
| Moving average, 28 days | 15.7% | 15.5% | 16.5% | 19.0% | +5.4% |
| Seasonal naive, weekly | 14.9% | 15.2% | 16.4% | 19.1% | +5.3% |
| Naive (last day) | 19.1% | 21.7% | 23.1% | 26.7% | +18.9% |

At two decimals, test WAPE over days 1-30 is 10.47% for LightGBM, 15.02% for Same day last year and 16.36% for Weekday mean, last 4 weeks.

Takeaways:

- **LightGBM is the best model at every reported horizon, on both validation and test.** On test it beats the validation-chosen baseline by 5.89 WAPE points (36.0% relative) over days 1-30; on validation the gap was 3.62 points (27.6% relative).
- **The model generalised; the best validation baseline did not.** From validation to test, LightGBM's days 1-30 WAPE moved from 9.5% to 10.5%, while Weekday mean, last 4 weeks moved from 13.1% to 16.4% and fell behind both last-year baselines.
- **The baseline drifts with horizon; LightGBM stays unbiased.** On test, the weekday-mean baseline's bias grows from -0.0% at day 1 to +11.4% at day 30 (peaking at +12.1% on day 28), and its WAPE from 11.3% to 21.2%. That is consistent with a flat recent level being carried into the seasonal decline from the July peak toward the January low (see the month profile in `reports/eda_summary.md`). LightGBM's bias stays between -0.9% and +0.1% on every horizon day.
- **Last-year features carry most of the signal.** By share of gain, the top features are `ly_mean_7` (57.4%), `weekday_mean_4w` (16.6%), `ly_sales` (12.3%) and `level_x_shape` (8.4%), which matches the strong yearly cycle in the data.

## Key figures

![Test WAPE and bias by horizon day](reports/figures/08_test_by_horizon.png)

Test WAPE and bias by horizon day: LightGBM against the validation-chosen baseline.

![Feature importance](reports/figures/07_feature_importance.png)

Top 15 LightGBM features by share of total gain.

![Total daily sales](reports/figures/01_daily_total.png)

Total daily sales across all stores and items, 2013-2017: strong weekly and yearly cycles on a rising trend.

More charts are in `reports/figures/`, and the full write-ups in `reports/eda_summary.md`, `reports/baselines.md`, `reports/lgbm_v1.md` and `reports/test_results.md`.

## How to run

Commands are for Windows. On macOS/Linux, replace `.venv\Scripts\python` with `.venv/bin/python`.

### 1. Setup

Requires Python 3.10+.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

### 2. Data

Download `train.csv` from the Kaggle [Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only) and save it as `data/raw/train.csv`. The data folder is gitignored, so the file is not in this repository.

### 3. Tests

```
.venv\Scripts\python -m pytest -q
```

### 4. Pipeline (in order)

```
.venv\Scripts\python scripts/eda.py
.venv\Scripts\python scripts/run_baselines.py
.venv\Scripts\python scripts/train_lgbm.py
.venv\Scripts\python scripts/train_lgbm.py --modes raw --learning-rate 0.1 --max-rounds 6000 --tag lr0.1
.venv\Scripts\python scripts/choose_final.py
.venv\Scripts\python scripts/evaluate_test.py
.venv\Scripts\python scripts/train_serving_model.py
```

| Script | What it does |
|---|---|
| `eda.py` | Data checks and charts: `reports/eda_summary.md`, figures 01-05 |
| `run_baselines.py` | Backtests the 6 baselines on validation: `reports/baselines.md` and `.csv` |
| `train_lgbm.py` | Trains the raw and ratio LightGBM variants and compares them with the baselines: `models/lgbm_raw.txt`, `models/lgbm_ratio.txt` and their `.json` model cards, `reports/lgbm_v1.md`, figures 06-07 |
| `train_lgbm.py ... --tag lr0.1` | The learning-rate 0.1 variant: `models/lgbm_raw_lr0.1.txt` and `.json` only |
| `choose_final.py` | Applies the selection rule to the validation results: `models/final_choice.json` |
| `evaluate_test.py` | The one-time test evaluation: `reports/test_results.md`, figure 08. Already run; the results are in `reports/test_results.md`. Re-running it overwrites that report. |
| `train_serving_model.py` | Refits the final configuration (same parameters, same 2980 rounds) on all the data for serving: `models/lgbm_serve.txt` and its card `models/lgbm_serve.json` |

The trained model files (`models/*.txt`) are gitignored; only the `.json` model cards are committed. **Run the pipeline through `scripts/train_serving_model.py` before using the API or dashboard.** They serve `models/lgbm_serve.txt`, and fall back to the validation model `models/lgbm_raw.txt` if it is missing; `GET /health` shows which one is in use.

### 5. API

```
.venv\Scripts\python -m uvicorn api.main:app --reload
```

| Endpoint | Returns |
|---|---|
| `GET /health` | Service status, which model is served (`lgbm_serve`, or the `lgbm_raw` fallback) and the last date it was trained on |
| `GET /forecast?store=1&item=1&horizon=30` | Daily forecast for one store-item series, starting the day after the last date in the data. `store` 1-10, `item` 1-50, `horizon` 1-30; invalid values return HTTP 422, a store-item not in the data returns 404, and a missing model file returns 503. |
| `GET /metrics` | The test results as JSON |

Interactive documentation is at `/docs` on the running server.

### 6. Dashboard

```
.venv\Scripts\python -m streamlit run app/dashboard.py
```

Pick a store and item to see the last 90 days of actual sales and the 30-day forecast. You can also forecast from an earlier origin and compare the forecast with what actually happened. The dashboard also shows test WAPE by model and the report figures.

### 7. Run with Docker

The `Dockerfile` packages the API (not the dashboard) on `python:3.13-slim`, running as a non-root user on port 8000. From the repo root:

```
docker build -t demandiq-api .
```

The sales data is kept out of the image (`.dockerignore` excludes `data/raw/`), so mount it read-only when you start the container:

```
# PowerShell
docker run --rm -p 8000:8000 -v "${PWD}/data/raw:/app/data/raw:ro" demandiq-api

# bash
docker run --rm -p 8000:8000 -v "$(pwd)/data/raw:/app/data/raw:ro" demandiq-api
```

Then open `http://localhost:8000/health` and `http://localhost:8000/docs`.

The trained model files (`models/*.txt`) are gitignored, so the image only contains them if you trained them locally before building (`scripts/train_lgbm.py`, `scripts/choose_final.py`, `scripts/train_serving_model.py`; see step 4). Otherwise mount `models/` too, by adding `-v "${PWD}/models:/app/models:ro"` (or `$(pwd)` in bash). Without the data or the model the container still starts and `/health` responds (its `data_file_exists` / `model_file_exists` fields show what is missing), but `/forecast` returns HTTP 503 with a message saying which file is missing and how to get it. `/metrics` works either way, since `reports/test_results.md` is in the image.

## Project structure

```
DemandIQ/
├── .github/workflows/
│   └── ci.yml               GitHub Actions: install requirements and run pytest on push to main and PRs
├── api/
│   └── main.py              FastAPI app: /health, /forecast, /metrics
├── app/
│   └── dashboard.py         Streamlit dashboard
├── data/
│   └── raw/train.csv        Kaggle data (gitignored, download it yourself)
├── models/
│   ├── final_choice.json    Chosen variant, selection rule and validation scores, fixed before the test run
│   ├── lgbm_*.json          Model cards: parameters, features, training origins, validation metrics
│   └── lgbm_*.txt           Trained LightGBM models (gitignored; lgbm_serve.txt is the one served)
├── reports/
│   ├── eda_summary.md       Data checks and key patterns
│   ├── baselines.md         Baseline backtest on validation
│   ├── lgbm_v1.md           LightGBM vs baselines on validation
│   ├── test_results.md      One-time test evaluation
│   └── figures/             Charts 01-08
├── scripts/
│   ├── eda.py               Data checks and EDA charts
│   ├── run_baselines.py     Baseline backtest
│   ├── train_lgbm.py        Train and validate LightGBM variants
│   ├── choose_final.py      Pick the final variant on validation only
│   ├── evaluate_test.py     One-time test evaluation
│   ├── train_serving_model.py  Refit the final configuration on all data, for serving
│   └── make_synthetic.py    Synthetic data with the same schema, for pipeline dry runs only
├── src/demandiq/
│   ├── data.py              Load and validate train.csv
│   ├── split.py             Time split and rolling origins
│   ├── metrics.py           WAPE, MAE, RMSE, sMAPE, bias
│   ├── baselines.py         The 6 baseline forecasters
│   ├── backtest.py          Rolling-origin backtest (each forecaster sees only data up to its origin)
│   ├── features.py          Leakage-safe origin-based features
│   ├── lgbm_model.py        LightGBM training, prediction and backtest wrapper
│   └── forecast.py          forecast(store, item, origin=None, horizon=30), used by the API and dashboard
├── tests/
│   ├── test_metrics.py
│   ├── test_baselines_and_split.py
│   ├── test_features.py     Includes the no-leakage test
│   ├── test_lgbm_model.py
│   └── test_api.py
├── .dockerignore            Keeps .venv, data/raw, mlruns and caches out of the image
├── Dockerfile               API container image (python:3.13-slim, non-root, port 8000)
├── pyproject.toml
└── requirements.txt
```

## Limitations and next steps

**Limitations**

- **Clean competition data.** There are no prices, promotions, holidays, stock-outs or new products. Real retail data is messier, and sales during a stock-out understate true demand.
- **Point forecasts only.** The model gives one number per day, with no prediction intervals. Inventory decisions need to know the uncertainty, not just the expected value.
- **Limited evaluation windows.** The test covers one window (9 weekly origins in Q4 2017), and model selection used 9 validation origins. Results on other seasons may differ.
- **A close call between variants.** The final variant (raw target, Poisson, learning rate 0.05) was picked by the pre-set rule over the learning-rate 0.1 variant by a margin within noise: 9.49% vs 9.51% validation WAPE over days 1-30. It also hit its 3000-round cap (best iteration 2980), so early stopping did not trigger.
- **The served model has no held-out score of its own.** The API and dashboard serve `models/lgbm_serve.txt`: the final configuration (raw target, Poisson, learning rate 0.05, 2980 rounds) refit on 192 weekly origins from 2014-04-01 to 2017-11-28, so its training targets run up to 2017-12-28 (the last days of 2017 still feed in as features). Because it is trained on all the data, nothing is left to test it on. Its expected accuracy is the test result above for the same configuration, refit on data up to 2017-09-30. The number of rounds was fixed on the smaller validation-era training set and not re-tuned for the larger one.

**Next steps**

- Prediction intervals: quantile LightGBM models or conformal intervals.
- Hierarchical reconciliation, so store-level and total forecasts add up consistently with the item-level ones.
- Turn forecasts into inventory decisions (reorder points and safety stock), the project's "inventory intelligence" goal.
- Monitoring of forecast accuracy in production, with scheduled retraining.
