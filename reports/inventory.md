# Inventory simulation: business impact on the test period

Source file: `train.csv`. 500 series, simulated days 2017-10-01 .. 2017-12-31 (92 days, 46,000 series-days). Run once; every setting below was fixed before the simulation was run and nothing was changed after seeing the results.

Bugs fixed after the test run: None.

## Setup (fixed in advance)

- **Periodic review** every 7 days at the end of the day: 13 reviews, 2017-09-30 .. 2017-12-23.
- **Lead time 7 days.** An order placed at the end of day o is available from the start of day o+7, before the next review, so no order is outstanding at a review.
- **Order-up-to policy.** Protection period = lead time + review period = 14 days. S = sum of the mean forecast over o+1..o+14 + z x sigma_daily x sqrt(14), z = NormalDist().inv_cdf(service level); order = max(0, S - on-hand at the end of day o). This is the arithmetic of `demandiq.inventory.policy_from_quantiles` over 14 days.
- **Demand** = actual daily sales. Lost sales (no backorders); sold = min(demand, available).
- **Starting stock** (both policies): each series' actual sales over 2017-09-24 .. 2017-09-30 (one week of cover), on hand at the end of 2017-09-30.
- **Model policy (LightGBM + quantile intervals).** At each review, p10/p50/p90 for o+1..o+14 from the test-era models, trained on data up to 2017-09-30 only. Features are built with `build_features(wide.loc[:o], [o], horizon=14)` (sales <= o only) and predicted with `intervals.predict_quantile_frame`. Mean = p50; sigma_daily = mean((p90 - p10) / 2.563) over the 14 days.
- Point model (p50): `lgbm_raw_test.txt`, last training target 2017-09-28, 2980 rounds.
- p10 model: `lgbm_q10_test.txt`, last training target 2017-09-28, 711 rounds.
- p90 model: `lgbm_q90_test.txt`, last training target 2017-09-28, 491 rounds.
- **Baseline policy (Weekday mean, last 4 weeks).** Mean = `weekday_mean(4)` at each review. sigma_daily per series = standard deviation (ddof=1) of that baseline's daily errors on 9 weekly validation origins 2017-06-30 .. 2017-08-25, horizons 1..14 (data <= 2017-09-30). Same z, same safety stock formula, same order-up-to logic.
- **Service levels** 0.80, 0.90, 0.95, 0.98, 0.99; 0.95 is the headline.

Metrics are pooled over all series-days. Fill rate = units sold / units demanded. A stockout day is a series-day with demand > available stock. Average inventory = mean end-of-day on-hand per series-day (also in days of average daily demand). Leftover per series per week = on-hand at the end of the day before each delivery arrives (stock that was not needed in that review cycle), averaged over series and the 13 deliveries.

## Headline comparison, target service level 95%

| Metric | LightGBM + quantile intervals | Weekday mean, last 4 weeks |
|---|---|---|
| Fill rate | 99.996% | 99.992% |
| Stockout days (series-days) | 11 | 20 |
| Stockout days, % of series-days | 0.02% | 0.04% |
| Units lost (unmet demand) | 100 | 196 |
| Average inventory held (units per series-day) | 258.9 | 333.7 |
| Average inventory held (days of average demand) | 4.74 | 6.10 |
| Leftover before delivery (units per series per week) | 99.2 | 172.9 |
| Total units ordered | 2,436,398 | 2,479,941 |
| Mean safety stock per review (units per series) | 43.4 | 63.5 |
| Mean order-up-to level S (units per series) | 796.4 | 876.8 |

Units demanded (both policies): 2,515,167.

**At a 95% target service level, the forecast-driven policy reached a 99.996% fill rate vs 99.992% for the baseline policy (+0.004 points), while holding 22.4% less average inventory (258.9 vs 333.7 units per series-day) and having 45% fewer stockout days (11 vs 20).**

Read along the baseline's curve (linear interpolation between the tested service levels), the baseline policy would need about 343.7 units of average inventory per series-day to match the model policy's 99.996% fill rate; the model policy holds 258.9 (-24.7%).

## Trade-off across service levels

| Policy | Target service level | z | Fill rate | Stockout days % | Avg inventory (units) | Avg inventory (days) | Leftover / series / week | Units ordered |
|---|---|---|---|---|---|---|---|---|
| LightGBM + quantile intervals | 80% | 0.842 | 99.982% | 0.10% | 239.1 | 4.37 | 79.6 | 2,426,657 |
| LightGBM + quantile intervals | 90% | 1.282 | 99.992% | 0.04% | 249.9 | 4.57 | 90.3 | 2,432,047 |
| LightGBM + quantile intervals | 95% | 1.645 | 99.996% | 0.02% | 258.9 | 4.74 | 99.2 | 2,436,398 |
| LightGBM + quantile intervals | 98% | 2.054 | 99.998% | 0.02% | 269.1 | 4.92 | 109.2 | 2,441,254 |
| LightGBM + quantile intervals | 99% | 2.326 | 99.999% | 0.01% | 275.8 | 5.04 | 115.9 | 2,444,474 |
| Weekday mean, last 4 weeks | 80% | 0.842 | 99.943% | 0.22% | 305.0 | 5.58 | 144.7 | 2,463,196 |
| Weekday mean, last 4 weeks | 90% | 1.282 | 99.980% | 0.10% | 320.7 | 5.86 | 160.1 | 2,472,613 |
| Weekday mean, last 4 weeks | 95% | 1.645 | 99.992% | 0.04% | 333.7 | 6.10 | 172.9 | 2,479,941 |
| Weekday mean, last 4 weeks | 98% | 2.054 | 99.998% | 0.01% | 348.5 | 6.37 | 187.5 | 2,487,980 |
| Weekday mean, last 4 weeks | 99% | 2.326 | 99.999% | 0.01% | 358.3 | 6.55 | 197.2 | 2,493,272 |

![Fill rate vs average inventory](figures/10_inventory_tradeoff.png)

## Forecast context over the simulated protection periods

Daily WAPE over each review's 14 forecast days (days up to 2017-12-31): LightGBM + quantile intervals 10.7%, Weekday mean, last 4 weeks 16.8%. Share of those days with actual sales inside the model's p10..p90 interval: 77.8% (nominal 80%). Mean sigma_daily: model 7.05, baseline 10.32 units.

## Caveats

- **sqrt(L) scaling assumes independent daily errors.** Forecast errors within a protection period are positively correlated in practice (a series running hot stays hot), so z x sigma x sqrt(14) can understate the true uncertainty of 14-day demand, for both policies.
- **Target service level is not fill rate.** z is set as if for a cycle service level under a normal approximation; the realised fill rate is a different, usually higher, number. Compare policies with each other and along the trade-off curve, not against the nominal target.
- **Lost sales, and demand = actual sales.** The data record sales, not demand. On days when the real store ran out, true demand is unknown and here equals what was sold; the simulation also treats the simulated shortfall as lost, with no backorders or substitution.
- **Protection period of 14 days.** With end-of-day reviews and start-of-day arrivals, the next delivery arrives at the start of day o+14, so the strict risk period is 13 days; using 14 adds about one day of safety for both policies alike.
- **One quarter of data.** 92 days, 13 review cycles, including the November-December pattern of this data set. The same policy on another period could rank differently.
- **No costs.** Holding, ordering and stockout costs are not modelled; the trade-off table lets a reader apply their own.
- The first 7 days before the first delivery are covered by the same starting stock in both policies.
