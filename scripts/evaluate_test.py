"""One-time evaluation on the test period (2017-10-01 .. 2017-12-31).

Usage: python scripts/evaluate_test.py [path/to/train.csv] [--report-dir DIR]
Reads models/final_choice.json (written by scripts/choose_final.py before this runs).
Writes <report-dir>/test_results.md and <report-dir>/figures/08_test_by_horizon.png
(default report-dir: reports). Use --report-dir elsewhere for a dry run on synthetic data.

Run this ONCE on the real data, after the model choice is fixed. Nothing is tuned here.
1. Refit the chosen variant, with its fixed number of rounds, on all training origins
   whose targets are on or before 2017-09-30 (train + validation). Built from data up to
   2017-09-30 only.
2. Test origins: weekly from 2017-09-30, keeping those whose 30 target days all fall in
   the test period.
3. Score LightGBM and all 6 baselines with backtest.py's backtest(), which hands each
   forecaster only the sales up to its origin.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from demandiq.backtest import backtest, to_wide  # noqa: E402
from demandiq.baselines import default_baselines  # noqa: E402
from demandiq.data import DEFAULT_PATH, load_sales  # noqa: E402
from demandiq.features import build_features, training_origins  # noqa: E402
from demandiq.lgbm_model import fit_lgbm, make_forecaster  # noqa: E402
from demandiq.metrics import bias, wape  # noqa: E402
from demandiq.split import DEFAULT_SPLIT, rolling_origins  # noqa: E402
from eda import ACCENT, INK, MUTED, style  # noqa: E402  (same chart style as the EDA)

HORIZON = 30
REPORT_HORIZONS = (7, 14, 30)
TRAIN_FIRST = "2014-04-01"  # same first training origin as scripts/train_lgbm.py
TEST_START, TEST_END = pd.Timestamp("2017-10-01"), pd.Timestamp("2017-12-31")
MODELS = ROOT / "models"
DAY = pd.Timedelta(days=1)


def main(path: Path, report_dir: Path) -> None:
    choice = json.loads((MODELS / "final_choice.json").read_text(encoding="utf-8"))
    chosen, mode, rounds = choice["chosen"], choice["target_mode"], choice["num_boost_round"]
    card = json.loads((ROOT / choice["model_card"]).read_text(encoding="utf-8"))
    val_refit = card["training_origins"]["all (refit)"]
    label = f"LightGBM final ({chosen})"
    print(f"Final model: {chosen} ({mode}), {rounds} rounds, learning_rate {choice['params']['learning_rate']}")

    df = load_sales(path)
    wide = to_wide(df)
    assert wide.index.max() == TEST_END, f"data ends {wide.index.max().date()}, expected {TEST_END.date()}"

    # 1. Refit on train + validation, never reading a test date.
    trainval = wide.loc[:DEFAULT_SPLIT.valid_end]
    train_origins = training_origins(trainval, TRAIN_FIRST, DEFAULT_SPLIT.valid_end, horizon=HORIZON)
    train_df = build_features(trainval, train_origins, horizon=HORIZON)
    assert train_df["date"].max() <= DEFAULT_SPLIT.valid_end
    print(f"Refit origins: {train_origins[0].date()} .. {train_origins[-1].date()} ({len(train_origins)}), "
          f"last target {train_df['date'].max().date()}", flush=True)
    t0 = time.perf_counter()
    booster, _ = fit_lgbm(train_df, None, mode, choice["params"], num_boost_round=rounds)
    refit_seconds = time.perf_counter() - t0
    print(f"Refit done in {refit_seconds:.0f} s", flush=True)
    del train_df

    # 2. Test origins.
    test_origins = rolling_origins(DEFAULT_SPLIT.valid_end, TEST_END, HORIZON, step=7)
    assert test_origins[0] + DAY == TEST_START and test_origins[-1] + HORIZON * DAY <= TEST_END
    n_test, n_series = len(test_origins), wide.shape[1]
    print(f"Test origins: {test_origins[0].date()} .. {test_origins[-1].date()} ({n_test}), "
          f"targets {TEST_START.date()} .. {(test_origins[-1] + HORIZON * DAY).date()}", flush=True)

    # 3. Score everything with backtest(): each forecaster sees wide.loc[:origin] only.
    lgbm = make_forecaster(booster, mode)
    forecasters = {**default_baselines(), label: lgbm}
    results = backtest(wide, forecasters, test_origins, horizon=HORIZON, report_horizons=REPORT_HORIZONS)

    # Validation numbers, fixed before this run.
    val_base = pd.read_csv(ROOT / "reports" / "baselines.csv")
    val_base_30 = val_base[val_base["horizon_days"] == HORIZON].set_index("model")["WAPE"]
    val_best_base = val_base_30.idxmin()  # the comparator chosen on validation, not on test

    # Per-horizon-day errors for the chart, plus a check against backtest()'s pooled score.
    actual = np.stack([wide.loc[o + DAY: o + HORIZON * DAY].to_numpy() for o in test_origins])
    lgbm_pred = np.stack([lgbm(wide.loc[:o], HORIZON) for o in test_origins])
    base_pred = np.stack([forecasters[val_best_base](wide.loc[:o], HORIZON) for o in test_origins])
    lgbm_30 = results[(results["model"] == label) & (results["horizon_days"] == HORIZON)].iloc[0]
    assert actual.shape == (n_test, HORIZON, n_series) and n_test * HORIZON * n_series == lgbm_pred.size
    assert np.isclose(wape(actual.ravel(), lgbm_pred.ravel()), lgbm_30["WAPE"], rtol=1e-9)
    by_h = pd.DataFrame({
        "h": np.arange(1, HORIZON + 1),
        "WAPE": [wape(actual[:, j], lgbm_pred[:, j]) for j in range(HORIZON)],
        "Bias": [bias(actual[:, j], lgbm_pred[:, j]) for j in range(HORIZON)],
        "base_WAPE": [wape(actual[:, j], base_pred[:, j]) for j in range(HORIZON)],
        "base_Bias": [bias(actual[:, j], base_pred[:, j]) for j in range(HORIZON)],
    })

    # Figure
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, col, title in ((axes[0], "WAPE", "Test WAPE by horizon day"),
                           (axes[1], "Bias", "Test bias by horizon day (+ = over-forecast)")):
        ax.plot(by_h["h"], by_h[col], color=ACCENT, linewidth=2, marker="o", markersize=3, label=label)
        ax.plot(by_h["h"], by_h[f"base_{col}"], color=MUTED, linewidth=1.5, label=val_best_base)
        style(ax, title, col)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlabel("Horizon day h", color=INK)
    axes[1].axhline(0, color=INK, linewidth=0.8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "08_test_by_horizon.png", dpi=130)
    plt.close(fig)

    # Report
    wape_table = results.pivot(index="model", columns="horizon_days", values="WAPE").sort_values(HORIZON)
    full = results[results["horizon_days"] == HORIZON].set_index("model").loc[wape_table.index]
    test_wape = wape_table.loc[label]
    val = {h: choice["validation_metrics"][f"days_1_{h}"]["WAPE"] for h in REPORT_HORIZONS}
    val_b = val_base.pivot(index="model", columns="horizon_days", values="WAPE").loc[val_best_base]
    test_b = wape_table.loc[val_best_base]

    base_w, lgbm_w = test_b[HORIZON], test_wape[HORIZON]
    points, relative = (base_w - lgbm_w) * 100, (base_w - lgbm_w) / base_w
    verdict = (
        f"**On test, {label} beats {val_best_base} (the best baseline on validation) by {points:.2f} WAPE points "
        f"({relative:.1%} relative): {base_w:.1%} -> {lgbm_w:.1%} at days 1-{HORIZON}.**"
        if points > 0 else
        f"**On test, {label} does NOT beat {val_best_base} (the best baseline on validation): "
        f"{-points:.2f} WAPE points worse ({lgbm_w:.1%} vs {base_w:.1%}) at days 1-{HORIZON}.**"
    )
    test_best_base = wape_table.drop(index=label)[HORIZON].idxmin()
    if test_best_base != val_best_base:
        verdict += (f" The best baseline on test is {test_best_base} at {wape_table.loc[test_best_base, HORIZON]:.1%}.")

    def pct_row(name, cells):
        return f"| {name} | " + " | ".join(f"{c:.1%}" for c in cells) + " |"

    lines = [
        "# Test results (one-time evaluation)",
        "",
        f"Source file: `{path.name}`. Test period {TEST_START.date()} .. {TEST_END.date()}, evaluated once.",
        "",
        f"**Model choice, fixed before this run** (`models/final_choice.json`). Rule: {choice['selection_rule']}. "
        f"{choice['reason']}",
        "",
        f"**Final model.** {mode} target, learning_rate {choice['params']['learning_rate']}, {rounds} boosting rounds "
        f"(the validation best_iteration, not re-tuned). Refit on {len(train_origins)} weekly origins "
        f"{train_origins[0].date()} .. {train_origins[-1].date()}, with every target on or before "
        f"{DEFAULT_SPLIT.valid_end.date()} (train + validation), built from data up to that date only. "
        f"Refit time {refit_seconds:.0f} s.",
        "",
        f"**Test backtest.** {n_test} weekly origins {test_origins[0].date()} .. {test_origins[-1].date()}, each "
        f"forecasting {HORIZON} days for {n_series} series (targets {TEST_START.date()} .. "
        f"{(test_origins[-1] + HORIZON * DAY).date()}). LightGBM and all {len(forecasters) - 1} baselines are scored by the same "
        "`backtest()` from `backtest.py`, which gives each forecaster only the sales up to its origin, "
        "so no feature can use later sales.",
        "",
        "**Process.** This script was run once on the real data. Nothing was changed after the test numbers "
        "were seen, and no bugs were fixed after the run.",
        "",
        "## WAPE by horizon, test (lower is better)",
        "",
        "| Model | Days 1-7 | Days 1-14 | Days 1-30 |",
        "|---|---|---|---|",
        *[pct_row(f"**{m}**" if m == label else m, (r[7], r[14], r[30])) for m, r in wape_table.iterrows()],
        "",
        f"## All metrics, days 1-{HORIZON}, test",
        "",
        "| Model | WAPE | MAE | RMSE | sMAPE | Bias |",
        "|---|---|---|---|---|---|",
        *[f"| {m} | {r.WAPE:.2%} | {r.MAE:.2f} | {r.RMSE:.2f} | {r.sMAPE:.2f} | {r.Bias:+.1%} |"
          for m, r in full.iterrows()],
        "",
        "## Validation vs test WAPE",
        "",
        "| Model | Val 1-7 | Val 1-14 | Val 1-30 | Test 1-7 | Test 1-14 | Test 1-30 |",
        "|---|---|---|---|---|---|---|",
        pct_row(label, [val[h] for h in REPORT_HORIZONS] + [test_wape[h] for h in REPORT_HORIZONS]),
        pct_row(f"{val_best_base} (best baseline on validation)",
                [val_b[h] for h in REPORT_HORIZONS] + [test_b[h] for h in REPORT_HORIZONS]),
        "",
        f"Validation used the model refit on origins {val_refit['first']} .. {val_refit['last']} "
        f"(targets up to {card['training_origins']['last_target_date']}); test uses the refit on data up to "
        f"{DEFAULT_SPLIT.valid_end.date()}, with the same number of rounds.",
        "",
        f"## By horizon day, test: {label} vs {val_best_base}",
        "",
        "![Test WAPE and bias by horizon day](figures/08_test_by_horizon.png)",
        "",
        f"| h | WAPE | Bias | {val_best_base} WAPE | {val_best_base} Bias |",
        "|---|---|---|---|---|",
        *[f"| {int(r.h)} | {r.WAPE:.1%} | {r.Bias:+.1%} | {r.base_WAPE:.1%} | {r.base_Bias:+.1%} |"
          for r in by_h.itertuples()],
        "",
        "## Result",
        "",
        verdict,
    ]
    report_dir.mkdir(parents=True, exist_ok=True)
    out = report_dir / "test_results.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"\nWrote {out}")
    print(verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    main(args.path, args.report_dir)
