"""Business impact on the test period: simulate two inventory policies on 2017-10-01 .. 2017-12-31.

Usage:
    python scripts/simulate_inventory.py [--data path/to/train.csv] [--point-model PATH]
        [--q10-model PATH] [--q90-model PATH] [--report-dir DIR]
Defaults: data/raw/train.csv, models/lgbm_raw_test.txt, models/lgbm_q10_test.txt,
models/lgbm_q90_test.txt, report dir reports/. Writes <report-dir>/inventory.md and
<report-dir>/figures/10_inventory_tradeoff.png. Use another --report-dir (and your own model
files) for a dry run on synthetic data, so nothing under reports/ or models/ is touched.

Run this ONCE on the real data. Every setting below was fixed before the test period was
simulated; nothing is tuned on the results.

Design (fixed)
--------------
- Periodic review every 7 days, at the END of the day: 2017-09-30 + 7k, k = 0..12 (last 2017-12-23).
- Lead time 7 days: an order placed at the end of day o is available from the start of day o+7,
  before the next review, so no order is outstanding at a review.
- Protection period = lead time + review period = 14 days. Order-up-to level
  S = sum(mean forecast over o+1..o+14) + z * sigma_daily * sqrt(14); order = max(0, S - on-hand).
- Days 2017-10-01 .. 2017-12-31, all series. Demand = actual daily sales, lost sales (no
  backorders), sold = min(demand, available). Both policies start with the same on-hand at the end
  of 2017-09-30: that series' actual sales over 2017-09-24 .. 2017-09-30 (one week of cover).
- Model policy: p10/p50/p90 from the TEST-ERA models (trained on data to 2017-09-30 only), built
  with build_features(wide.loc[:o], [o], horizon=14) and intervals.predict_quantile_frame;
  sigma_daily = mean((p90 - p10) / 2.563) over the 14 days.
- Baseline policy: mean = weekday_mean(4) at each review; sigma_daily per series = standard
  deviation (ddof=1) of that baseline's daily errors on the validation origins (weekly
  2017-06-30 .. 2017-08-25, horizons 1..14, data <= 2017-09-30 only).
- Service levels 0.80, 0.90, 0.95, 0.98, 0.99 for both policies; 0.95 is the headline.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import lightgbm as lgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import eda  # noqa: E402
from demandiq import intervals  # noqa: E402
from demandiq.backtest import to_wide  # noqa: E402
from demandiq.baselines import weekday_mean  # noqa: E402
from demandiq.data import DEFAULT_PATH, load_sales  # noqa: E402
from demandiq.features import build_features  # noqa: E402
from demandiq.inventory import (  # noqa: E402
    Z_DENOMINATOR, order_up_to_level, simulate_order_up_to, summarize_simulation, z_score,
)
from demandiq.split import DEFAULT_SPLIT, rolling_origins  # noqa: E402
from eda import ACCENT, INK, MUTED, save, style  # noqa: E402

MODELS = ROOT / "models"
DAY = pd.Timedelta(days=1)

# --- fixed design (do not change after the test run) ---
DATA_CUT = DEFAULT_SPLIT.valid_end                    # 2017-09-30: models and sigma use data <= this
SIM_START, SIM_END = pd.Timestamp("2017-10-01"), pd.Timestamp("2017-12-31")
FIRST_REVIEW, REVIEW_PERIOD, N_REVIEWS = pd.Timestamp("2017-09-30"), 7, 13
LEAD_TIME = 7
PROTECTION = LEAD_TIME + REVIEW_PERIOD                # 14 days
INITIAL_COVER = (pd.Timestamp("2017-09-24"), pd.Timestamp("2017-09-30"))
VAL_FIRST, VAL_LAST = pd.Timestamp("2017-06-30"), pd.Timestamp("2017-08-25")
SERVICE_LEVELS = (0.80, 0.90, 0.95, 0.98, 0.99)
HEADLINE_SL = 0.95
BASELINE_NAME = "Weekday mean, last 4 weeks"
MODEL_NAME = "LightGBM + quantile intervals"
# If a bug is ever fixed after the one test run, describe it here (it is printed in the report).
POST_RUN_FIXES = "None."


def card_for(model_path: Path) -> dict:
    card = model_path.with_suffix(".json")
    return json.loads(card.read_text(encoding="utf-8")) if card.exists() else {}


def last_target(card: dict) -> str | None:
    return card.get("last_target_date") or card.get("training_origins", {}).get("last_target_date")


def load_booster(path: Path, what: str) -> lgb.Booster:
    if not path.exists():
        raise FileNotFoundError(f"{what} not found at {path}")
    lt = last_target(card_for(path))
    if lt is not None and pd.Timestamp(lt) > DATA_CUT:
        raise ValueError(f"{path.name} was trained on targets up to {lt}, after {DATA_CUT.date()}: "
                         "it has seen the test period")
    return lgb.Booster(model_file=str(path))


def model_forecasts(wide: pd.DataFrame, reviews: pd.DatetimeIndex, point, q10, q90, target_mode: str) -> np.ndarray:
    """(reviews, series, 14, 3) array of [p10, p50, p90], each review built from sales <= o only."""
    n_series = wide.shape[1]
    stores = wide.columns.get_level_values(0).to_numpy()
    items = wide.columns.get_level_values(1).to_numpy()
    out = np.empty((len(reviews), n_series, PROTECTION, 3))
    for k, o in enumerate(reviews):
        history = wide.loc[:o]
        assert history.index[-1] == o
        feats = build_features(history, [o], horizon=PROTECTION, with_target=False)
        q = np.asarray(intervals.predict_quantile_frame(feats, point, q10, q90, target_mode=target_mode))
        assert q.shape == (len(feats), 3), q.shape
        # rows are ordered series (wide column order) > h
        assert (feats["store"].to_numpy().reshape(n_series, PROTECTION)[:, 0].astype(int) == stores).all()
        assert (feats["item"].to_numpy().reshape(n_series, PROTECTION)[:, 0].astype(int) == items).all()
        assert (feats["h"].to_numpy().reshape(n_series, PROTECTION)[0] == np.arange(1, PROTECTION + 1)).all()
        out[k] = q.reshape(n_series, PROTECTION, 3)
    return out


def baseline_sigma(wide: pd.DataFrame) -> tuple[np.ndarray, list[pd.Timestamp]]:
    """Per-series std (ddof=1) of the baseline's daily errors on the validation origins, h = 1..14."""
    origins = rolling_origins(VAL_FIRST, DATA_CUT, PROTECTION, step=7)
    origins = [o for o in origins if o <= VAL_LAST]
    assert origins[0] == VAL_FIRST and origins[-1] == VAL_LAST, (origins[0], origins[-1])
    assert origins[-1] + PROTECTION * DAY <= DATA_CUT
    fc = weekday_mean(4)
    errors = []
    for o in origins:
        actual = wide.loc[o + DAY: o + PROTECTION * DAY].to_numpy()
        assert len(actual) == PROTECTION
        errors.append(actual - fc(wide.loc[:o], PROTECTION))
    errors = np.concatenate(errors)  # (origins * 14, series)
    return errors.std(axis=0, ddof=1), origins


def run_policy(demand, on_hand0, review_pos, mean_fc, sigma, sl) -> dict:
    S = order_up_to_level(mean_fc, sigma, sl)  # (reviews, series)
    res = simulate_order_up_to(demand, on_hand0, review_pos, S, LEAD_TIME)
    out = summarize_simulation(res)
    out["mean_order_up_to"] = float(S.mean())
    out["mean_safety_stock"] = float((S - mean_fc.sum(axis=-1)).mean())
    return out


def main(data_path: Path, point_path: Path, q10_path: Path, q90_path: Path, report_dir: Path) -> None:
    t0 = time.perf_counter()
    point_card = card_for(point_path)
    target_mode = point_card.get("target_mode", "raw")
    point = load_booster(point_path, "Test-era point model")
    q10 = load_booster(q10_path, "Test-era p10 model (python scripts/train_quantiles.py)")
    q90 = load_booster(q90_path, "Test-era p90 model (python scripts/train_quantiles.py)")

    wide = to_wide(load_sales(data_path))
    assert wide.index.max() >= SIM_END, f"data ends {wide.index.max().date()}, need {SIM_END.date()}"
    n_series = wide.shape[1]

    reviews = pd.DatetimeIndex([FIRST_REVIEW + REVIEW_PERIOD * k * DAY for k in range(N_REVIEWS)])
    assert reviews[-1] == pd.Timestamp("2017-12-23")
    sim_days = pd.date_range(SIM_START, SIM_END, freq="D")
    demand = wide.loc[sim_days].to_numpy(dtype=np.float64)          # (92, series)
    review_pos = np.array([(o - SIM_START).days for o in reviews])  # -1, 6, 13, ...
    on_hand0 = wide.loc[INITIAL_COVER[0]:INITIAL_COVER[1]].sum().to_numpy(dtype=np.float64)
    assert len(wide.loc[INITIAL_COVER[0]:INITIAL_COVER[1]]) == 7

    # Model policy inputs
    q = model_forecasts(wide, reviews, point, q10, q90, target_mode)
    model_mean = q[..., 1]                                              # (reviews, series, 14)
    model_sigma = ((q[..., 2] - q[..., 0]) / Z_DENOMINATOR).mean(axis=-1)  # (reviews, series)

    # Baseline policy inputs
    base_sigma_series, val_origins = baseline_sigma(wide)
    wm = weekday_mean(4)
    base_mean = np.stack([wm(wide.loc[:o], PROTECTION).T for o in reviews])  # (reviews, series, 14)
    base_sigma = np.broadcast_to(base_sigma_series, (len(reviews), n_series))

    # Forecast accuracy over the protection periods actually simulated (context, not tuned on)
    actual_14 = np.full_like(model_mean, np.nan)
    for k, o in enumerate(reviews):
        block = wide.loc[o + DAY: min(o + PROTECTION * DAY, SIM_END)].to_numpy().T
        actual_14[k, :, :block.shape[1]] = block
    known = np.isfinite(actual_14)
    wape = {name: np.abs(actual_14 - m)[known].sum() / actual_14[known].sum()
            for name, m in ((MODEL_NAME, model_mean), (BASELINE_NAME, base_mean))}
    coverage = float(((actual_14 >= q[..., 0]) & (actual_14 <= q[..., 2]))[known].mean())

    results = {}
    for sl in SERVICE_LEVELS:
        results[(MODEL_NAME, sl)] = run_policy(demand, on_hand0, review_pos, model_mean, model_sigma, sl)
        results[(BASELINE_NAME, sl)] = run_policy(demand, on_hand0, review_pos, base_mean, base_sigma, sl)
    table = pd.DataFrame.from_dict(results, orient="index")
    table.index = pd.MultiIndex.from_tuples(table.index, names=["policy", "service_level"])
    print(table[["fill_rate", "stockout_pct", "avg_inventory", "avg_inventory_days",
                 "leftover_per_series_week", "units_ordered"]].to_string())

    # --- figure ---
    eda.FIG = report_dir / "figures"  # eda.save writes to eda.FIG
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for name, color, lw in ((MODEL_NAME, ACCENT, 2.2), (BASELINE_NAME, MUTED, 1.8)):
        sub = table.loc[name]
        ax.plot(sub["avg_inventory"], sub["fill_rate"], color=color, linewidth=lw, marker="o", markersize=5,
                label=name)
        for sl, r in sub.iterrows():
            ax.annotate(f"{sl:.0%}", (r["avg_inventory"], r["fill_rate"]), textcoords="offset points",
                        xytext=(6, -10) if name == MODEL_NAME else (-6, 6),
                        ha="left" if name == MODEL_NAME else "right", fontsize=8, color=color)
    style(ax, "Fill rate vs average inventory, test period", "Fill rate")
    ax.set_xlabel("Average inventory held (units per series-day)", color=INK)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=None))  # decimals follow the range
    ax.legend(frameon=False, loc="best", title="Point labels: target service level", title_fontsize=8)
    save(fig, "10_inventory_tradeoff.png")

    # --- report ---
    m, b = results[(MODEL_NAME, HEADLINE_SL)], results[(BASELINE_NAME, HEADLINE_SL)]
    inv_change = (m["avg_inventory"] - b["avg_inventory"]) / b["avg_inventory"]
    fill_pts = (m["fill_rate"] - b["fill_rate"]) * 100
    so_change = (m["stockout_days"] - b["stockout_days"]) / b["stockout_days"] if b["stockout_days"] else float("nan")
    headline = (
        f"**At a {HEADLINE_SL:.0%} target service level, the forecast-driven policy reached a "
        f"{m['fill_rate']:.3%} fill rate vs {b['fill_rate']:.3%} for the baseline policy "
        f"({fill_pts:+.3f} points), while holding {abs(inv_change):.1%} "
        f"{'less' if inv_change < 0 else 'more'} average inventory ({m['avg_inventory']:.1f} vs "
        f"{b['avg_inventory']:.1f} units per series-day) and having "
        + (f"{abs(so_change):.0%} {'fewer' if so_change < 0 else 'more'} stockout days "
           f"({m['stockout_days']:,} vs {b['stockout_days']:,})" if np.isfinite(so_change)
           else f"{m['stockout_days']:,} stockout days vs {b['stockout_days']:,}")
        + ".**"
    )

    # Inventory the baseline would need for the model's headline fill rate: linear interpolation
    # along its tested curve (only inside the tested range, and only if the curve is increasing).
    base_curve = table.loc[BASELINE_NAME].sort_index()
    bf, bi = base_curve["fill_rate"].to_numpy(), base_curve["avg_inventory"].to_numpy()
    if (np.diff(bf) > 0).all() and bf[0] <= m["fill_rate"] <= bf[-1]:
        need = float(np.interp(m["fill_rate"], bf, bi))
        matched = (f"Read along the baseline's curve (linear interpolation between the tested service levels), "
                   f"the baseline policy would need about {need:.1f} units of average inventory per series-day "
                   f"to match the model policy's {m['fill_rate']:.3%} fill rate; the model policy holds "
                   f"{m['avg_inventory']:.1f} ({(m['avg_inventory'] - need) / need:+.1%}).")
    else:
        matched = (f"The model policy's {m['fill_rate']:.3%} fill rate lies outside the baseline's tested range "
                   f"({bf.min():.3%} .. {bf.max():.3%}), so no matched-fill-rate comparison is interpolated.")

    def fmt_row(label, key, f):
        return f"| {label} | {f(m[key])} | {f(b[key])} |"

    pct = lambda v: f"{v:.2%}"  # noqa: E731
    units = lambda v: f"{v:,.1f}"  # noqa: E731
    total = lambda v: f"{v:,.0f}"  # noqa: E731
    days = lambda v: f"{v:.2f}"  # noqa: E731
    n_series_days = n_series * len(sim_days)

    def card_line(path: Path, label: str) -> str:
        c = card_for(path)
        lt = last_target(c)
        extra = f", last training target {lt}" if lt else ", no model card found"
        rounds = c.get("num_boost_round")
        extra += f", {rounds} rounds" if rounds else ""
        return f"- {label}: `{path.name}`{extra}."

    trade_rows = []
    for (name, sl), r in sorted(results.items(), key=lambda kv: (kv[0][0] != MODEL_NAME, kv[0][1])):
        trade_rows.append(
            f"| {name} | {sl:.0%} | {z_score(sl):.3f} | {r['fill_rate']:.3%} | {r['stockout_pct']:.2%} | "
            f"{r['avg_inventory']:.1f} | {r['avg_inventory_days']:.2f} | {r['leftover_per_series_week']:.1f} | "
            f"{r['units_ordered']:,.0f} |")

    lines = [
        "# Inventory simulation: business impact on the test period",
        "",
        f"Source file: `{data_path.name}`. {n_series} series, simulated days {SIM_START.date()} .. {SIM_END.date()} "
        f"({len(sim_days)} days, {n_series_days:,} series-days). Run once; every setting below was fixed before "
        "the simulation was run and nothing was changed after seeing the results.",
        "",
        f"Bugs fixed after the test run: {POST_RUN_FIXES}",
        "",
        "## Setup (fixed in advance)",
        "",
        f"- **Periodic review** every {REVIEW_PERIOD} days at the end of the day: {N_REVIEWS} reviews, "
        f"{reviews[0].date()} .. {reviews[-1].date()}.",
        f"- **Lead time {LEAD_TIME} days.** An order placed at the end of day o is available from the start of day "
        f"o+{LEAD_TIME}, before the next review, so no order is outstanding at a review.",
        f"- **Order-up-to policy.** Protection period = lead time + review period = {PROTECTION} days. "
        f"S = sum of the mean forecast over o+1..o+{PROTECTION} + z x sigma_daily x sqrt({PROTECTION}), "
        "z = NormalDist().inv_cdf(service level); order = max(0, S - on-hand at the end of day o). "
        "This is the arithmetic of `demandiq.inventory.policy_from_quantiles` over 14 days.",
        f"- **Demand** = actual daily sales. Lost sales (no backorders); sold = min(demand, available).",
        f"- **Starting stock** (both policies): each series' actual sales over {INITIAL_COVER[0].date()} .. "
        f"{INITIAL_COVER[1].date()} (one week of cover), on hand at the end of {FIRST_REVIEW.date()}.",
        f"- **Model policy ({MODEL_NAME}).** At each review, p10/p50/p90 for o+1..o+{PROTECTION} from the "
        f"test-era models, trained on data up to {DATA_CUT.date()} only. Features are built with "
        "`build_features(wide.loc[:o], [o], horizon=14)` (sales <= o only) and predicted with "
        "`intervals.predict_quantile_frame`. Mean = p50; sigma_daily = mean((p90 - p10) / 2.563) over the 14 days.",
        card_line(point_path, "Point model (p50)"),
        card_line(q10_path, "p10 model"),
        card_line(q90_path, "p90 model"),
        f"- **Baseline policy ({BASELINE_NAME}).** Mean = `weekday_mean(4)` at each review. sigma_daily per "
        f"series = standard deviation (ddof=1) of that baseline's daily errors on {len(val_origins)} weekly "
        f"validation origins {val_origins[0].date()} .. {val_origins[-1].date()}, horizons 1..{PROTECTION} "
        f"(data <= {DATA_CUT.date()}). Same z, same safety stock formula, same order-up-to logic.",
        f"- **Service levels** {', '.join(f'{s:.2f}' for s in SERVICE_LEVELS)}; {HEADLINE_SL:.2f} is the headline.",
        "",
        "Metrics are pooled over all series-days. Fill rate = units sold / units demanded. A stockout day is a "
        "series-day with demand > available stock. Average inventory = mean end-of-day on-hand per series-day "
        "(also in days of average daily demand). Leftover per series per week = on-hand at the end of the day "
        "before each delivery arrives (stock that was not needed in that review cycle), averaged over series "
        f"and the {N_REVIEWS} deliveries.",
        "",
        f"## Headline comparison, target service level {HEADLINE_SL:.0%}",
        "",
        f"| Metric | {MODEL_NAME} | {BASELINE_NAME} |",
        "|---|---|---|",
        fmt_row("Fill rate", "fill_rate", lambda v: f"{v:.3%}"),
        fmt_row("Stockout days (series-days)", "stockout_days", lambda v: f"{v:,}"),
        fmt_row("Stockout days, % of series-days", "stockout_pct", pct),
        fmt_row("Units lost (unmet demand)", "units_lost", total),
        fmt_row("Average inventory held (units per series-day)", "avg_inventory", units),
        fmt_row("Average inventory held (days of average demand)", "avg_inventory_days", days),
        fmt_row("Leftover before delivery (units per series per week)", "leftover_per_series_week", units),
        fmt_row("Total units ordered", "units_ordered", total),
        fmt_row("Mean safety stock per review (units per series)", "mean_safety_stock", units),
        fmt_row("Mean order-up-to level S (units per series)", "mean_order_up_to", units),
        "",
        f"Units demanded (both policies): {m['units_demanded']:,.0f}.",
        "",
        headline,
        "",
        matched,
        "",
        "## Trade-off across service levels",
        "",
        "| Policy | Target service level | z | Fill rate | Stockout days % | Avg inventory (units) | "
        "Avg inventory (days) | Leftover / series / week | Units ordered |",
        "|---|---|---|---|---|---|---|---|---|",
        *trade_rows,
        "",
        "![Fill rate vs average inventory](figures/10_inventory_tradeoff.png)",
        "",
        "## Forecast context over the simulated protection periods",
        "",
        f"Daily WAPE over each review's 14 forecast days (days up to {SIM_END.date()}): "
        f"{MODEL_NAME} {wape[MODEL_NAME]:.1%}, {BASELINE_NAME} {wape[BASELINE_NAME]:.1%}. "
        f"Share of those days with actual sales inside the model's p10..p90 interval: {coverage:.1%} (nominal 80%). "
        f"Mean sigma_daily: model {model_sigma.mean():.2f}, baseline {base_sigma_series.mean():.2f} units.",
        "",
        "## Caveats",
        "",
        "- **sqrt(L) scaling assumes independent daily errors.** Forecast errors within a protection period are "
        "positively correlated in practice (a series running hot stays hot), so z x sigma x sqrt(14) can "
        "understate the true uncertainty of 14-day demand, for both policies.",
        "- **Target service level is not fill rate.** z is set as if for a cycle service level under a normal "
        "approximation; the realised fill rate is a different, usually higher, number. Compare policies with each "
        "other and along the trade-off curve, not against the nominal target.",
        "- **Lost sales, and demand = actual sales.** The data record sales, not demand. On days when the real "
        "store ran out, true demand is unknown and here equals what was sold; the simulation also treats the "
        "simulated shortfall as lost, with no backorders or substitution.",
        f"- **Protection period of {PROTECTION} days.** With end-of-day reviews and start-of-day arrivals, the "
        f"next delivery arrives at the start of day o+{PROTECTION}, so the strict risk period is "
        f"{PROTECTION - 1} days; using {PROTECTION} adds about one day of safety for both policies alike.",
        f"- **One quarter of data.** {len(sim_days)} days, {N_REVIEWS} review cycles, including the "
        "November-December pattern of this data set. The same policy on another period could rank differently.",
        "- **No costs.** Holding, ordering and stockout costs are not modelled; the trade-off table lets a reader "
        "apply their own.",
        f"- The first {review_pos[1] + 1} days before the first delivery are covered by the same starting stock in "
        "both policies.",
    ]
    report_dir.mkdir(parents=True, exist_ok=True)
    out = report_dir / "inventory.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"\nWrote {out} and {eda.FIG / '10_inventory_tradeoff.png'} in {time.perf_counter() - t0:.0f} s")
    print(headline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--point-model", type=Path, default=MODELS / "lgbm_raw_test.txt")
    parser.add_argument("--q10-model", type=Path, default=MODELS / f"{intervals.TEST_MODELS[0.1]}.txt")
    parser.add_argument("--q90-model", type=Path, default=MODELS / f"{intervals.TEST_MODELS[0.9]}.txt")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    main(args.data, args.point_model, args.q10_model, args.q90_model, args.report_dir)
