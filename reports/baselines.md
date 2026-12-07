# Baseline results

Source file: `train.csv`  
Backtest: 9 weekly origins from 2017-06-30 to 2017-08-25, each forecasting 30 days, 500 store-item series. Test period untouched.

## WAPE by horizon (lower is better)

| Model | Days 1-7 | Days 1-14 | Days 1-30 |
|---|---|---|---|
| Weekday mean, last 4 weeks | 11.6% | 12.1% | 13.1% |
| Same day last year | 13.4% | 13.4% | 13.5% |
| Last year x recent growth | 13.5% | 13.6% | 13.7% |
| Seasonal naive, weekly | 13.6% | 14.0% | 14.9% |
| Moving average, 28 days | 15.1% | 15.4% | 15.7% |
| Naive (last day) | 17.9% | 18.4% | 19.1% |

## All metrics, days 1-30

| Model | WAPE | MAE | RMSE | sMAPE | Bias |
|---|---|---|---|---|---|
| Weekday mean, last 4 weeks | 13.1% | 9.06 | 11.75 | 14.19 | +5.5% |
| Same day last year | 13.5% | 9.35 | 12.14 | 15.68 | -3.9% |
| Last year x recent growth | 13.7% | 9.43 | 12.21 | 15.61 | -0.3% |
| Seasonal naive, weekly | 14.9% | 10.28 | 13.41 | 16.26 | +4.4% |
| Moving average, 28 days | 15.7% | 10.83 | 14.23 | 16.57 | +4.4% |
| Naive (last day) | 19.1% | 13.20 | 17.31 | 19.93 | +8.4% |

**Best baseline: Weekday mean, last 4 weeks** at 13.1% WAPE over 30 days. This is the number the ML models in step 2 have to beat.
