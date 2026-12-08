"""Train LightGBM v1 on the origin-based features and compare it with the baselines
on exactly the same backtest.

Usage:
  python scripts/train_lgbm.py [path/to/train.csv]
      The v1 run: both target modes with the default settings. Writes models/lgbm_<mode>.txt
      and .json, reports/lgbm_v1.md, reports/figures/06_lgbm_by_horizon.png and
      reports/figures/07_feature_importance.png
  python scripts/train_lgbm.py --modes raw --learning-rate 0.1 --max-rounds 6000 --tag lr0.1
      A variant: any non-default setting needs --tag. Writes models/lgbm_<mode>_<tag>.txt
      and .json only; the v1 report and figures are not touched.

Only dates up to 2017-09-30 (train + validation) are loaded; the test period is never used.

Steps
1. Training origins: weekly from 2014-04-01, every target on or before 2017-06-30.
2. Early stopping: fit on the earlier origins, stop on the last 13. Fit origins whose
   targets would overlap the early-stopping targets are dropped, so the two sets
   share no target dates.
3. Refit on all training origins with the best number of rounds.
4. Evaluate on the 9 weekly validation origins used by scripts/run_baselines.py,
   pooled over origins and series for days 1-7, 1-14 and 1-30, as in backtest.py.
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
from demandiq.backtest import to_wide  # noqa: E402
from demandiq.baselines import default_baselines  # noqa: E402
from demandiq.data import DEFAULT_PATH, load_sales  # noqa: E402
from demandiq.features import build_features, training_origins  # noqa: E402
from demandiq.lgbm_model import (  # noqa: E402
    CATEGORICAL,
    EARLY_STOPPING_ROUNDS,
    FEATURES,
    MAX_BOOST_ROUND,
    fit_lgbm,
    model_params,
    predict_lgbm,
)
from demandiq.metrics import bias, score, wape  # noqa: E402
from demandiq.split import DEFAULT_SPLIT, rolling_origins  # noqa: E402
from eda import ACCENT, INK, MUTED, save, style  # noqa: E402  (same chart style as the EDA)

HORIZON = 30
REPORT_HORIZONS = (7, 14, 30)
TRAIN_FIRST = "2014-04-01"
N_EARLY_STOP_ORIGINS = 13
MODES = ("raw", "ratio")
LABELS = {"raw": "LightGBM v1, raw (Poisson)", "ratio": "LightGBM v1, ratio to mean_28 (L2)"}
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
DAY = pd.Timedelta(days=1)


def span(origins) -> dict:
    return {"first": str(origins[0].date()), "last": str(origins[-1].date()), "n_origins": len(origins)}


def describe(origins) -> str:
    return f"{origins[0].date()} .. {origins[-1].date()} ({len(origins)} origins)"


def backtest_order(values: np.ndarray, n_origins: int, n_series: int) -> np.ndarray:
    """Feature-row order (origin > series > h) -> backtest.py order (origin > day > series)."""
    return np.asarray(values, dtype=float).reshape(n_origins, n_series, HORIZON).transpose(0, 2, 1)


def pooled(actual: np.ndarray, pred: np.ndarray, h: int) -> dict[str, float]:
    """Score days 1..h pooled over origins and series. Arrays are (origins, day, series)."""
    return score(actual[:, :h, :].ravel(), pred[:, :h, :].ravel())


def main(
    path: Path,
    modes: tuple[str, ...] = MODES,
    learning_rate: float | None = None,
    max_rounds: int = MAX_BOOST_ROUND,
    tag: str | None = None,
) -> None:
    params = {"learning_rate": learning_rate} if learning_rate is not None else None
    # a. Data: never past the end of validation.
    df = load_sales(path)
    df = df[df["date"] <= DEFAULT_SPLIT.valid_end]
    wide = to_wide(df)
    assert wide.index.max() <= DEFAULT_SPLIT.valid_end
    n_series = wide.shape[1]

    # b. Training origins and the early-stopping split.
    train_origins = training_origins(wide, TRAIN_FIRST, DEFAULT_SPLIT.train_end, horizon=HORIZON)
    es_origins = train_origins[-N_EARLY_STOP_ORIGINS:]
    fit_origins = [o for o in train_origins[:-N_EARLY_STOP_ORIGINS] if o + HORIZON * DAY < es_origins[0] + DAY]
    n_gap = len(train_origins) - len(es_origins) - len(fit_origins)
    print(f"All training origins : {describe(train_origins)}, last target {(train_origins[-1] + HORIZON * DAY).date()}")
    print(f"Fit origins          : {describe(fit_origins)}, targets up to {(fit_origins[-1] + HORIZON * DAY).date()}")
    print(f"Early-stop origins   : {describe(es_origins)}, targets from {(es_origins[0] + DAY).date()}")
    print(f"Dropped (overlap gap): {n_gap} origins")

    train_all = build_features(wide, train_origins, horizon=HORIZON)
    fit_df = train_all[train_all["origin"].isin(fit_origins)]
    es_df = train_all[train_all["origin"].isin(es_origins)]
    assert fit_df["date"].max() < es_df["date"].min()

    # d. Evaluation rows: the same 9 origins as the baselines.
    eval_origins = rolling_origins(DEFAULT_SPLIT.train_end, DEFAULT_SPLIT.valid_end, HORIZON, step=7)
    eval_df = build_features(wide, eval_origins, horizon=HORIZON)
    assert len(eval_df) == 9 * 500 * 30, len(eval_df)
    assert eval_df["date"].max() <= DEFAULT_SPLIT.valid_end
    n_eval = len(eval_origins)

    # Check 1: our actuals are exactly the ones backtest.py scores.
    actual = backtest_order(eval_df["target"], n_eval, n_series)
    bt_actual = np.stack([wide.loc[o + DAY: o + HORIZON * DAY].to_numpy() for o in eval_origins])
    assert np.array_equal(actual, bt_actual), "evaluation targets differ from backtest.py actuals"

    # Check 2: re-running the best baseline on these origins reproduces reports/baselines.csv.
    base = pd.read_csv(REPORTS / "baselines.csv")
    base_30 = base[base["horizon_days"] == HORIZON].set_index("model")
    best_base = base_30["WAPE"].idxmin()
    forecaster = default_baselines()[best_base]
    base_pred = np.stack([forecaster(wide.loc[:o], HORIZON) for o in eval_origins])
    assert np.isclose(wape(actual.ravel(), base_pred.ravel()), base_30.loc[best_base, "WAPE"], rtol=1e-9), \
        "best baseline does not reproduce reports/baselines.csv"

    # c. Fit (early stopping) and refit for each target mode.
    results, preds, boosters = {}, {}, {}
    for mode in modes:
        print(f"\n[{mode}] early-stopping fit (cap {max_rounds} rounds) ...", flush=True)
        t0 = time.perf_counter()
        _, best_iteration = fit_lgbm(fit_df, es_df, mode, params, num_boost_round=max_rounds)
        es_seconds = time.perf_counter() - t0
        # lgb.train returns the model truncated to best_iteration, so count rounds from the stopping
        # rule instead: training stops EARLY_STOPPING_ROUNDS after the best round, or at the cap.
        stopped_early = best_iteration + EARLY_STOPPING_ROUNDS <= max_rounds
        rounds_trained = best_iteration + EARLY_STOPPING_ROUNDS if stopped_early else max_rounds
        print(f"[{mode}] best_iteration {best_iteration}, trained {rounds_trained} of {max_rounds} rounds, "
              f"early stopping {'triggered' if stopped_early else 'did NOT trigger (hit the cap)'} "
              f"({es_seconds:.0f} s); refit on all origins ...", flush=True)
        t0 = time.perf_counter()
        booster, _ = fit_lgbm(train_all, None, mode, params, num_boost_round=best_iteration)
        refit_seconds = time.perf_counter() - t0
        print(f"[{mode}] refit done ({refit_seconds:.0f} s)", flush=True)

        pred = backtest_order(predict_lgbm(booster, eval_df, mode), n_eval, n_series)
        metrics = {f"days_1_{h}": pooled(actual, pred, h) for h in REPORT_HORIZONS}
        print(f"[{mode}] WAPE " + "  ".join(f"1-{h}: {metrics[f'days_1_{h}']['WAPE']:.2%}" for h in REPORT_HORIZONS))
        results[mode] = {
            "best_iteration": best_iteration,
            "early_stop_seconds": es_seconds,
            "refit_seconds": refit_seconds,
            "metrics": metrics,
        }
        preds[mode], boosters[mode] = pred, booster

        # e. Save the model (ignored by git) and a small JSON card (committed).
        MODELS.mkdir(exist_ok=True)
        stem = f"lgbm_{mode}" + (f"_{tag}" if tag else "")
        booster.save_model(MODELS / f"{stem}.txt")
        card = {
            "model": "LightGBM",
            "variant": stem,
            "lightgbm_version": lgb.__version__,
            "target_mode": mode,
            "params": model_params(mode, params),
            "best_iteration": best_iteration,
            "refit_num_boost_round": best_iteration,
            "early_stopping": {
                "rounds": EARLY_STOPPING_ROUNDS,
                "metric": "l1",
                "max_rounds": max_rounds,
                "rounds_trained": rounds_trained,
                "triggered": stopped_early,
            },
            "features": FEATURES,
            "categorical_features": CATEGORICAL,
            "training_origins": {
                "all (refit)": span(train_origins),
                "fit (early-stopping run)": span(fit_origins),
                "early_stopping": span(es_origins),
                "dropped_to_avoid_overlap": n_gap,
                "last_target_date": str((train_origins[-1] + HORIZON * DAY).date()),
            },
            "evaluation_origins": span(eval_origins),
            "train_seconds": {"early_stop_fit": round(es_seconds, 1), "refit": round(refit_seconds, 1)},
            "metrics": metrics,
        }
        (MODELS / f"{stem}.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8", newline="\n")

    if tag:
        print(f"\nTagged run '{tag}': model and card saved; the v1 report and figures are not touched.")
        return

    # f. Report.
    best_mode = min(MODES, key=lambda m: results[m]["metrics"][f"days_1_{HORIZON}"]["WAPE"])
    best_pred = preds[best_mode]
    best_label = LABELS[best_mode]

    wape_table = base.pivot(index="model", columns="horizon_days", values="WAPE")
    for mode in MODES:
        wape_table.loc[LABELS[mode]] = [results[mode]["metrics"][f"days_1_{h}"]["WAPE"] for h in REPORT_HORIZONS]
    wape_table = wape_table.sort_values(HORIZON)

    full = {LABELS[m]: results[m]["metrics"][f"days_1_{HORIZON}"] for m in MODES}
    full[f"{best_base} (best baseline)"] = base_30.loc[best_base, ["WAPE", "MAE", "RMSE", "sMAPE", "Bias"]].to_dict()

    by_h = pd.DataFrame({
        "h": np.arange(1, HORIZON + 1),
        "WAPE": [wape(actual[:, j], best_pred[:, j]) for j in range(HORIZON)],
        "Bias": [bias(actual[:, j], best_pred[:, j]) for j in range(HORIZON)],
        "base_WAPE": [wape(actual[:, j], base_pred[:, j]) for j in range(HORIZON)],
        "base_Bias": [bias(actual[:, j], base_pred[:, j]) for j in range(HORIZON)],
    })

    gain = boosters[best_mode].feature_importance(importance_type="gain")
    importance = (pd.Series(gain, index=boosters[best_mode].feature_name()) / gain.sum()).sort_values(ascending=False)
    top = importance.head(15)

    # Per-store and per-item error, all 30 days pooled. Rows in backtest order: origin > day > series.
    stores = np.tile(wide.columns.get_level_values(0).to_numpy(), n_eval * HORIZON)
    items = np.tile(wide.columns.get_level_values(1).to_numpy(), n_eval * HORIZON)
    rows = pd.DataFrame({"store": stores, "item": items, "actual": actual.ravel(),
                         "pred": best_pred.ravel(), "base": base_pred.ravel()})

    def group_errors(key: str) -> pd.DataFrame:
        return rows.groupby(key).apply(
            lambda g: pd.Series({"WAPE": wape(g["actual"], g["pred"]), "Bias": bias(g["actual"], g["pred"]),
                                 "base_WAPE": wape(g["actual"], g["base"])}),
            include_groups=False,
        )

    by_store = group_errors("store")
    worst_items = group_errors("item").sort_values("WAPE", ascending=False).head(5)

    # Figures
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot(by_h["h"], by_h["WAPE"], color=ACCENT, linewidth=2, marker="o", markersize=3, label=best_label)
    axes[0].plot(by_h["h"], by_h["base_WAPE"], color=MUTED, linewidth=1.5, label=best_base)
    style(axes[0], "WAPE by horizon day", "WAPE")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(by_h["h"], by_h["Bias"], color=ACCENT, linewidth=2, marker="o", markersize=3, label=best_label)
    axes[1].plot(by_h["h"], by_h["base_Bias"], color=MUTED, linewidth=1.5, label=best_base)
    axes[1].axhline(0, color=INK, linewidth=0.8)
    style(axes[1], "Bias by horizon day (+ = over-forecast)", "Bias")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    for ax in axes:
        ax.set_xlabel("Horizon day h", color=INK)
    save(fig, "06_lgbm_by_horizon.png")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(top.index[::-1], top.values[::-1], color=ACCENT)
    style(ax, f"Top 15 features by gain ({best_mode} model)")
    ax.grid(False, axis="y")
    ax.grid(axis="x", color="#e5e8ec", linewidth=0.8)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Share of total gain", color=INK)
    save(fig, "07_feature_importance.png")

    lgbm_w = results[best_mode]["metrics"][f"days_1_{HORIZON}"]["WAPE"]
    base_w = base_30.loc[best_base, "WAPE"]
    points, relative = (base_w - lgbm_w) * 100, (base_w - lgbm_w) / base_w
    verdict = (
        f"**Improvement over the best baseline ({best_base}): {points:.2f} WAPE points "
        f"({relative:.1%} relative), {base_w:.1%} -> {lgbm_w:.1%} at days 1-{HORIZON}.**"
        if points > 0 else
        f"**Not better than the best baseline ({best_base}): {-points:.2f} WAPE points worse "
        f"({-relative:.1%} relative), {base_w:.1%} vs {lgbm_w:.1%} at days 1-{HORIZON}.**"
    )

    fit_end = (fit_origins[-1] + HORIZON * DAY).date()
    lines = [
        "# LightGBM v1 vs baselines",
        "",
        f"Source file: `{path.name}`, dates up to {DEFAULT_SPLIT.valid_end.date()} only. Test period untouched.  ",
        "Model: one global LightGBM over all 500 series, direct multi-horizon (h = 1..30 is a feature), "
        "features from `demandiq.features` (computed only from sales up to each origin).",
        "",
        "**Training.** "
        f"Weekly origins {describe(train_origins)}; last training target {(train_origins[-1] + HORIZON * DAY).date()}. "
        f"Early stopping (l1, 100 rounds): fit on {describe(fit_origins)} (targets up to {fit_end}), "
        f"stop on the last {N_EARLY_STOP_ORIGINS}: {describe(es_origins)}; "
        f"{n_gap} origins in between were dropped so no target dates overlap. "
        "Each variant was then refit on all training origins with its best number of rounds.",
        "",
        "**Evaluation.** "
        f"The same {n_eval} weekly origins as the baselines ({eval_origins[0].date()} .. {eval_origins[-1].date()}), "
        f"each forecasting {HORIZON} days for {n_series} series, pooled as in `backtest.py`. "
        "Checked in the script: the actuals are identical to `backtest.py`'s, and re-running the best baseline "
        "reproduces its WAPE in `baselines.csv`.",
        "",
        "## WAPE by horizon (lower is better)",
        "",
        "| Model | Days 1-7 | Days 1-14 | Days 1-30 |",
        "|---|---|---|---|",
        *[f"| {'**' + m + '**' if m.startswith('LightGBM') else m} | {r[7]:.1%} | {r[14]:.1%} | {r[30]:.1%} |"
          for m, r in wape_table.iterrows()],
        "",
        f"## All metrics, days 1-{HORIZON}",
        "",
        "| Model | WAPE | MAE | RMSE | sMAPE | Bias |",
        "|---|---|---|---|---|---|",
        *[f"| {m} | {r['WAPE']:.2%} | {r['MAE']:.2f} | {r['RMSE']:.2f} | {r['sMAPE']:.2f} | {r['Bias']:+.1%} |"
          for m, r in full.items()],
        "",
        "Training: " + "; ".join(
            f"{m}: best_iteration {results[m]['best_iteration']}, early-stopping fit {results[m]['early_stop_seconds']:.0f} s, "
            f"refit {results[m]['refit_seconds']:.0f} s" for m in MODES) + ".",
        "",
        f"## By horizon day: {best_label}",
        "",
        f"Better variant on days 1-{HORIZON} WAPE. Compared with {best_base}.",
        "",
        "![WAPE and bias by horizon day](figures/06_lgbm_by_horizon.png)",
        "",
        f"| h | WAPE | Bias | {best_base} WAPE |",
        "|---|---|---|---|",
        *[f"| {int(r.h)} | {r.WAPE:.1%} | {r.Bias:+.1%} | {r.base_WAPE:.1%} |" for r in by_h.itertuples()],
        "",
        f"## Top 15 features by gain: {best_label}",
        "",
        "![Feature importance](figures/07_feature_importance.png)",
        "",
        "| Rank | Feature | Share of gain |",
        "|---|---|---|",
        *[f"| {i} | {f} | {v:.1%} |" for i, (f, v) in enumerate(top.items(), 1)],
        "",
        f"## Error by store and worst items, days 1-{HORIZON}: {best_label}",
        "",
        f"| Store | WAPE | Bias | {best_base} WAPE |",
        "|---|---|---|---|",
        *[f"| {s} | {r.WAPE:.1%} | {r.Bias:+.1%} | {r.base_WAPE:.1%} |" for s, r in by_store.iterrows()],
        "",
        f"| Worst items | WAPE | Bias | {best_base} WAPE |",
        "|---|---|---|---|",
        *[f"| {i} | {r.WAPE:.1%} | {r.Bias:+.1%} | {r.base_WAPE:.1%} |" for i, r in worst_items.iterrows()],
        "",
        "## Result",
        "",
        verdict,
        "",
        "Note: both variants and the choice between them were judged on these validation origins, "
        "so this number is slightly optimistic. The untouched test period gives the final, unbiased figure.",
    ]
    out = REPORTS / "lgbm_v1.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"\nWrote {out}")
    print(verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--learning-rate", type=float, default=None, help="default: lgbm_model.DEFAULT_PARAMS")
    parser.add_argument("--max-rounds", type=int, default=MAX_BOOST_ROUND, help="early-stopping cap on boosting rounds")
    parser.add_argument("--tag", default=None, help="name for a non-default run; required with any non-default setting")
    args = parser.parse_args()
    non_default = tuple(args.modes) != MODES or args.learning_rate is not None or args.max_rounds != MAX_BOOST_ROUND
    if non_default and not args.tag:
        parser.error("non-default settings need --tag, so they do not overwrite the v1 models and report")
    main(args.path, tuple(args.modes), args.learning_rate, args.max_rounds, args.tag)
