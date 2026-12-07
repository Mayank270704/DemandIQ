# EDA summary

Source file: `train.csv`

## Data checks

| Check | Value |
|---|---|
| Rows | 913,000 |
| Stores | 10 |
| Items | 50 |
| Store-item series | 500 |
| Date range | 2013-01-01 to 2017-12-31 |
| Duplicate (date, store, item) rows | 0 |
| Missing values | 0 |
| Negative sales | 0 |
| Zero-sales days | 1 |
| Series with missing dates | 0 |

All checks passed.

## Key patterns

- **Weekly cycle:** the strongest day is Sun at 1.19x an average day; the weakest is Mon at 0.79x.
- **Yearly cycle:** peak month is Jul (1.28x average); lowest is Jan (0.68x).
- **Trend:** year-over-year growth 2014: +15.0%, 2015: +4.4%, 2016: +8.6%, 2017: +3.6%.
- **Stores:** the largest store sells 1.8x the smallest.
- **Items:** the best-selling item sells 4.8x the slowest.
- **Series level:** average daily sales per store-item range from 12.7 to 112.6 units (median 50.0).
- **Structure:** an item's share of a store's sales varies by only 0.3% (mean coefficient of variation) across stores. Low values mean demand is close to *store effect x item effect x calendar*, so one global model across all series should work well.

## Charts

![Daily total](figures/01_daily_total.png)
![Weekday](figures/02_weekday.png)
![Month](figures/03_month.png)
![Yearly](figures/04_yearly.png)
![Stores and items](figures/05_store_item.png)

## What this means for modelling

- Weekday and month must be features; yearly lags (364 days) are likely strong.
- The trend means flat baselines (moving averages) will under-forecast later periods.
- Store and item IDs carry real signal; a global model can share patterns across all series.
