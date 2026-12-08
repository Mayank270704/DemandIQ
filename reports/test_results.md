# Test results (one-time evaluation)

Source file: `train.csv`. Test period 2017-10-01 .. 2017-12-31, evaluated once.

**Model choice, fixed before this run** (`models/final_choice.json`). Rule: lowest validation WAPE over days 1-30 (9 weekly origins, 2017-06-30 .. 2017-08-25). lgbm_raw has the lowest validation WAPE over days 1-30 (9.49%); runner-up lgbm_raw_lr0.1 at 9.51% (0.02 points behind). Note: early stopping did not trigger for this variant (it hit its round cap).

**Final model.** raw target, learning_rate 0.05, 2980 boosting rounds (the validation best_iteration, not re-tuned). Refit on 179 weekly origins 2014-04-01 .. 2017-08-29, with every target on or before 2017-09-30 (train + validation), built from data up to that date only. Refit time 214 s.

**Test backtest.** 9 weekly origins 2017-09-30 .. 2017-11-25, each forecasting 30 days for 500 series (targets 2017-10-01 .. 2017-12-25). LightGBM and all 6 baselines are scored by the same `backtest()` from `backtest.py`, which gives each forecaster only the sales up to its origin, so no feature can use later sales.

**Process.** This script was run once on the real data. Nothing was changed after the test numbers were seen, and no bugs were fixed after the run.

## WAPE by horizon, test (lower is better)

| Model | Days 1-7 | Days 1-14 | Days 1-30 |
|---|---|---|---|
| **LightGBM final (lgbm_raw)** | 10.3% | 10.3% | 10.5% |
| Same day last year | 14.7% | 14.8% | 15.0% |
| Last year x recent growth | 14.9% | 15.0% | 15.2% |
| Weekday mean, last 4 weeks | 12.7% | 13.9% | 16.4% |
| Moving average, 28 days | 15.5% | 16.5% | 19.0% |
| Seasonal naive, weekly | 15.2% | 16.4% | 19.1% |
| Naive (last day) | 21.7% | 23.1% | 26.7% |

## All metrics, days 1-30, test

| Model | WAPE | MAE | RMSE | sMAPE | Bias |
|---|---|---|---|---|---|
| LightGBM final (lgbm_raw) | 10.47% | 5.95 | 7.72 | 12.03 | -0.4% |
| Same day last year | 15.02% | 8.53 | 11.16 | 17.55 | -4.1% |
| Last year x recent growth | 15.21% | 8.64 | 11.26 | 17.51 | -0.3% |
| Weekday mean, last 4 weeks | 16.36% | 9.30 | 12.49 | 17.70 | +5.3% |
| Moving average, 28 days | 19.01% | 10.80 | 14.25 | 20.07 | +5.4% |
| Seasonal naive, weekly | 19.15% | 10.88 | 14.53 | 20.67 | +5.3% |
| Naive (last day) | 26.72% | 15.18 | 20.07 | 26.48 | +18.9% |

## Validation vs test WAPE

| Model | Val 1-7 | Val 1-14 | Val 1-30 | Test 1-7 | Test 1-14 | Test 1-30 |
|---|---|---|---|---|---|---|
| LightGBM final (lgbm_raw) | 9.4% | 9.4% | 9.5% | 10.3% | 10.3% | 10.5% |
| Weekday mean, last 4 weeks (best baseline on validation) | 11.6% | 12.1% | 13.1% | 12.7% | 13.9% | 16.4% |

Validation used the model refit on origins 2014-04-01 .. 2017-05-30 (targets up to 2017-06-29); test uses the refit on data up to 2017-09-30, with the same number of rounds.

## By horizon day, test: LightGBM final (lgbm_raw) vs Weekday mean, last 4 weeks

![Test WAPE and bias by horizon day](figures/08_test_by_horizon.png)

| h | WAPE | Bias | Weekday mean, last 4 weeks WAPE | Weekday mean, last 4 weeks Bias |
|---|---|---|---|---|
| 1 | 9.6% | -0.6% | 11.3% | -0.0% |
| 2 | 11.5% | -0.3% | 13.3% | +0.1% |
| 3 | 10.9% | -0.4% | 12.7% | -0.3% |
| 4 | 10.8% | -0.2% | 12.4% | +0.4% |
| 5 | 10.1% | -0.9% | 11.8% | -0.2% |
| 6 | 10.0% | -0.5% | 14.0% | +3.4% |
| 7 | 9.7% | -0.7% | 13.8% | +3.4% |
| 8 | 9.7% | -0.5% | 13.7% | +2.3% |
| 9 | 11.7% | -0.3% | 15.6% | +2.8% |
| 10 | 10.9% | -0.3% | 15.1% | +2.5% |
| 11 | 10.9% | -0.1% | 14.9% | +3.0% |
| 12 | 10.2% | -0.8% | 14.4% | +2.3% |
| 13 | 10.1% | -0.6% | 16.4% | +6.0% |
| 14 | 9.8% | -0.7% | 16.2% | +6.0% |
| 15 | 9.8% | -0.6% | 15.9% | +5.0% |
| 16 | 11.8% | -0.2% | 17.6% | +5.5% |
| 17 | 11.1% | -0.1% | 17.4% | +5.2% |
| 18 | 11.0% | +0.1% | 17.1% | +5.7% |
| 19 | 10.4% | -0.7% | 16.7% | +4.9% |
| 20 | 10.1% | -0.6% | 18.6% | +8.7% |
| 21 | 9.9% | -0.4% | 18.6% | +8.9% |
| 22 | 9.9% | -0.4% | 17.9% | +7.8% |
| 23 | 11.9% | -0.2% | 19.4% | +8.3% |
| 24 | 11.2% | -0.1% | 19.4% | +8.0% |
| 25 | 11.0% | -0.0% | 19.2% | +8.5% |
| 26 | 10.5% | -0.9% | 18.8% | +7.7% |
| 27 | 10.3% | -0.6% | 20.5% | +11.7% |
| 28 | 10.1% | -0.1% | 20.9% | +12.1% |
| 29 | 10.1% | -0.1% | 19.8% | +10.9% |
| 30 | 12.0% | -0.0% | 21.2% | +11.4% |

## Result

**On test, LightGBM final (lgbm_raw) beats Weekday mean, last 4 weeks (the best baseline on validation) by 5.89 WAPE points (36.0% relative): 16.4% -> 10.5% at days 1-30.** The best baseline on test is Same day last year at 15.0%.
