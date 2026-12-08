# LightGBM v1 vs baselines

Source file: `train.csv`, dates up to 2017-09-30 only. Test period untouched.  
Model: one global LightGBM over all 500 series, direct multi-horizon (h = 1..30 is a feature), features from `demandiq.features` (computed only from sales up to each origin).

**Training.** Weekly origins 2014-04-01 .. 2017-05-30 (166 origins); last training target 2017-06-29. Early stopping (l1, 100 rounds): fit on 2014-04-01 .. 2017-01-31 (149 origins) (targets up to 2017-03-02), stop on the last 13: 2017-03-07 .. 2017-05-30 (13 origins); 4 origins in between were dropped so no target dates overlap. Each variant was then refit on all training origins with its best number of rounds.

**Evaluation.** The same 9 weekly origins as the baselines (2017-06-30 .. 2017-08-25), each forecasting 30 days for 500 series, pooled as in `backtest.py`. Checked in the script: the actuals are identical to `backtest.py`'s, and re-running the best baseline reproduces its WAPE in `baselines.csv`.

## WAPE by horizon (lower is better)

| Model | Days 1-7 | Days 1-14 | Days 1-30 |
|---|---|---|---|
| **LightGBM v1, raw (Poisson)** | 9.4% | 9.4% | 9.5% |
| **LightGBM v1, ratio to mean_28 (L2)** | 9.5% | 9.5% | 9.5% |
| Weekday mean, last 4 weeks | 11.6% | 12.1% | 13.1% |
| Same day last year | 13.4% | 13.4% | 13.5% |
| Last year x recent growth | 13.5% | 13.6% | 13.7% |
| Seasonal naive, weekly | 13.6% | 14.0% | 14.9% |
| Moving average, 28 days | 15.1% | 15.4% | 15.7% |
| Naive (last day) | 17.9% | 18.4% | 19.1% |

## All metrics, days 1-30

| Model | WAPE | MAE | RMSE | sMAPE | Bias |
|---|---|---|---|---|---|
| LightGBM v1, raw (Poisson) | 9.49% | 6.55 | 8.51 | 10.85 | -0.4% |
| LightGBM v1, ratio to mean_28 (L2) | 9.54% | 6.59 | 8.51 | 10.93 | +0.8% |
| Weekday mean, last 4 weeks (best baseline) | 13.11% | 9.06 | 11.75 | 14.19 | +5.5% |

Training: raw: best_iteration 2980, early-stopping fit 251 s, refit 220 s; ratio: best_iteration 1294, early-stopping fit 56 s, refit 72 s.

## By horizon day: LightGBM v1, raw (Poisson)

Better variant on days 1-30 WAPE. Compared with Weekday mean, last 4 weeks.

![WAPE and bias by horizon day](figures/06_lgbm_by_horizon.png)

| h | WAPE | Bias | Weekday mean, last 4 weeks WAPE |
|---|---|---|---|
| 1 | 8.9% | -0.9% | 11.0% |
| 2 | 8.6% | -0.9% | 10.6% |
| 3 | 10.5% | -0.4% | 12.9% |
| 4 | 9.9% | -0.1% | 12.2% |
| 5 | 9.8% | -0.0% | 12.0% |
| 6 | 9.2% | +0.0% | 11.4% |
| 7 | 9.3% | -0.4% | 11.9% |
| 8 | 9.0% | -0.5% | 11.9% |
| 9 | 8.7% | -0.7% | 11.8% |
| 10 | 10.5% | -0.3% | 13.8% |
| 11 | 10.1% | +0.1% | 13.0% |
| 12 | 9.9% | +0.2% | 12.7% |
| 13 | 9.3% | +0.0% | 12.2% |
| 14 | 9.4% | -0.6% | 12.8% |
| 15 | 9.1% | -0.7% | 13.0% |
| 16 | 8.7% | -0.7% | 12.8% |
| 17 | 10.6% | -0.3% | 14.7% |
| 18 | 10.2% | -0.0% | 13.8% |
| 19 | 9.9% | -0.0% | 13.5% |
| 20 | 9.4% | -0.5% | 13.0% |
| 21 | 9.4% | -0.5% | 13.7% |
| 22 | 9.2% | -0.9% | 14.1% |
| 23 | 8.8% | -0.6% | 13.8% |
| 24 | 10.7% | -0.3% | 15.7% |
| 25 | 10.3% | -0.2% | 14.6% |
| 26 | 10.2% | -0.4% | 14.3% |
| 27 | 9.5% | -0.6% | 13.8% |
| 28 | 9.5% | -0.5% | 14.5% |
| 29 | 9.2% | -0.8% | 15.1% |
| 30 | 9.0% | -0.3% | 15.0% |

## Top 15 features by gain: LightGBM v1, raw (Poisson)

![Feature importance](figures/07_feature_importance.png)

| Rank | Feature | Share of gain |
|---|---|---|
| 1 | ly_mean_7 | 57.4% |
| 2 | weekday_mean_4w | 16.6% |
| 3 | ly_sales | 12.3% |
| 4 | level_x_shape | 8.4% |
| 5 | day_of_week | 1.6% |
| 6 | mean_7 | 1.4% |
| 7 | month | 0.7% |
| 8 | item | 0.4% |
| 9 | day_of_year | 0.4% |
| 10 | mean_28 | 0.2% |
| 11 | is_weekend | 0.1% |
| 12 | mean_91 | 0.1% |
| 13 | store | 0.1% |
| 14 | ly_seasonal_ratio | 0.1% |
| 15 | h | 0.1% |

## Error by store and worst items, days 1-30: LightGBM v1, raw (Poisson)

| Store | WAPE | Bias | Weekday mean, last 4 weeks WAPE |
|---|---|---|---|
| 1 | 10.0% | -0.2% | 13.6% |
| 2 | 8.7% | -0.9% | 12.3% |
| 3 | 8.9% | -0.2% | 12.6% |
| 4 | 9.3% | -0.4% | 13.1% |
| 5 | 10.9% | -0.4% | 14.5% |
| 6 | 10.9% | -0.1% | 14.7% |
| 7 | 11.3% | -0.6% | 14.6% |
| 8 | 8.7% | -0.3% | 12.4% |
| 9 | 9.3% | -0.2% | 12.5% |
| 10 | 8.8% | -0.8% | 12.7% |

| Worst items | WAPE | Bias | Weekday mean, last 4 weeks WAPE |
|---|---|---|---|
| 5 | 16.3% | +0.4% | 19.9% |
| 4 | 15.5% | -0.2% | 19.2% |
| 41 | 15.2% | -1.7% | 18.3% |
| 27 | 14.8% | -1.2% | 18.3% |
| 47 | 14.3% | -1.1% | 18.1% |

## Result

**Improvement over the best baseline (Weekday mean, last 4 weeks): 3.62 WAPE points (27.6% relative), 13.1% -> 9.5% at days 1-30.**

Note: both variants and the choice between them were judged on these validation origins, so this number is slightly optimistic. The untouched test period gives the final, unbiased figure.
