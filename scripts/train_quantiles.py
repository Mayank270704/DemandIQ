"""Train the p10 / p90 quantile models and evaluate the 80% prediction interval [p10, p90].

Usage:
  python scripts/train_quantiles.py [path/to/train.csv]
      The real run: trains 8 models, writes models/lgbm_q{10,90}_{val,test,serve}.txt (gitignored)
      and .json cards, reports/intervals.md and reports/figures/09_intervals.png.
  python scripts/train_quantiles.py --eval-only
      Re-runs only the evaluation from the saved models and cards (nothing is retrained).
  --models-dir / --report-dir / --max-rounds are for dry runs on synthetic data only.

Settings, fixed up front and not tuned: lgbm_model.DEFAULT_PARAMS with objective "quantile"
(alpha 0.1 / 0.9), metric "quantile", learning_rate 0.1, early stopping 100 rounds, cap 6000.
p50 is the point model of the same era (validation: lgbm_raw; test: lgbm_raw_test).

Steps (each alpha), with exactly the point model's origins (scripts/train_lgbm.py,
scripts/evaluate_test.py, scripts/train_serving_model.py):
1. Validation era, data to 2017-09-30, targets to 2017-06-30 (166 weekly origins from 2014-04-01).
   Early stopping: fit on the earlier origins, stop on the last 13 (no shared target dates)
   -> best_iteration. Refit on all 166 origins with best_iteration -> lgbm_q*_val.
2. Test era: refit on the 179 origins with targets to 2017-09-30 -> lgbm_q*_test.
3. Serving: refit on the 192 origins with targets to 2017-12-31 -> lgbm_q*_serve.
4. Evaluate on the 9 validation origins (2017-06-30 .. 2017-08-25) and, once, on the
   9 test origins (2017-09-30 .. 2017-11-25), pooled over origins and series as in backtest.py.
"""
import argparse
import json
import sys
import time
from datetime import date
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
from demandiq.data import DEFAULT_PATH, load_sales  # noqa: E402
from demandiq.features import build_features, training_origins  # noqa: E402
from demandiq.intervals import (  # noqa: E402
    QUANTILE_MAX_ROUNDS,
    fit_quantile,
    quantile_params,
    raw_quantile_frame,
)
from demandiq.lgbm_model import CATEGORICAL, EARLY_STOPPING_ROUNDS, FEATURES  # noqa: E402
from demandiq.metrics import wape  # noqa: E402
from demandiq.split import DEFAULT_SPLIT, rolling_origins  # noqa: E402
from eda import ACCENT, INK, MUTED, style  # noqa: E402  (same chart style as the EDA)

HORIZON = 30
TRAIN_FIRST = "2014-04-01"
N_EARLY_STOP_ORIGINS = 13
ALPHAS = (0.1, 0.9)
TAG = {0.1: "q10", 0.9: "q90"}
TEST_END = pd.Timestamp("2017-12-31")
POINT_MODELS = {"validation": "lgbm_raw", "test": "lgbm_raw_test"}
EXAMPLE_SERIES = (1, 1)  # store 1, item 1: fixed before any result was seen
DAY = pd.Timedelta(days=1)


def span(origins) -> dict:
    return {"first": str(origins[0].date()), "last": str(origins[-1].date()), "n_origins": len(origins),
            "last_target_date": str((origins[-1] + HORIZON * DAY).date())}


def describe(origins) -> str:
    return f"{origins[0].date()} .. {origins[-1].date()} ({len(origins)} origins)"


def stem(alpha: float, era: str) -> str:
    return f"lgbm_{TAG[alpha]}_{era}"


def write_card(models_dir: Path, name: str, card: dict) -> None:
    (models_dir / f"{name}.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_card(models_dir: Path, name: str) -> dict:
    return json.loads((models_dir / f"{name}.json").read_text(encoding="utf-8"))


# --- training --------------------------------------------------------------------------------

def train_all(wide: pd.DataFrame, models_dir: Path, max_rounds: int) -> None:
    trainval = wide.loc[:DEFAULT_SPLIT.valid_end]
    eras = {
        # era: (data visible, last target date, purpose)
        "val": (trainval, DEFAULT_SPLIT.train_end, "validation era: scored on the validation origins"),
        "test": (trainval, DEFAULT_SPLIT.valid_end, "test era: data to 2017-09-30, scored once on the test origins"),
        "serve": (wide, wide.index[-1], "serving: refit on all data; not evaluated on held-out data"),
    }
    base = {"model": "LightGBM quantile regression", "lightgbm_version": lgb.__version__,
            "target": "sales in units", "features": FEATURES, "categorical_features": CATEGORICAL}
    es_info: dict[float, dict] = {}
    models_dir.mkdir(parents=True, exist_ok=True)

    for era, (data, last, purpose) in eras.items():
        origins = training_origins(data, TRAIN_FIRST, last, horizon=HORIZON)
        train_df = build_features(data, origins, horizon=HORIZON)
        assert train_df["date"].max() <= last
        print(f"\n[{era}] training origins {describe(origins)}, last target {train_df['date'].max().date()}, "
              f"{len(train_df):,} rows", flush=True)

        if era == "val":  # early stopping, exactly as scripts/train_lgbm.py
            es_origins = origins[-N_EARLY_STOP_ORIGINS:]
            fit_origins = [o for o in origins[:-N_EARLY_STOP_ORIGINS] if o + HORIZON * DAY < es_origins[0] + DAY]
            n_gap = len(origins) - len(es_origins) - len(fit_origins)
            fit_df = train_df[train_df["origin"].isin(fit_origins)]
            es_df = train_df[train_df["origin"].isin(es_origins)]
            assert fit_df["date"].max() < es_df["date"].min()
            print(f"[val] fit {describe(fit_origins)}; early stop {describe(es_origins)}; dropped {n_gap}", flush=True)
            for alpha in ALPHAS:
                t0 = time.perf_counter()
                _, best = fit_quantile(fit_df, es_df, alpha, num_boost_round=max_rounds)
                seconds = time.perf_counter() - t0
                # lgb.train returns the model truncated to best_iteration: count rounds from the stopping rule.
                triggered = best + EARLY_STOPPING_ROUNDS <= max_rounds
                es_info[alpha] = {
                    "rounds": EARLY_STOPPING_ROUNDS, "metric": "quantile", "max_rounds": max_rounds,
                    "best_iteration": best,
                    "rounds_trained": best + EARLY_STOPPING_ROUNDS if triggered else max_rounds,
                    "triggered": triggered,
                    "fit_origins": span(fit_origins), "early_stopping_origins": span(es_origins),
                    "dropped_to_avoid_overlap": n_gap, "seconds": round(seconds, 1),
                }
                print(f"[val] alpha {alpha}: best_iteration {best}, early stopping "
                      f"{'triggered' if triggered else 'did NOT trigger (hit the cap)'} ({seconds:.0f} s)", flush=True)
            del fit_df, es_df

        for alpha in ALPHAS:
            rounds = es_info[alpha]["best_iteration"]
            t0 = time.perf_counter()
            booster, _ = fit_quantile(train_df, None, alpha, num_boost_round=rounds)
            seconds = time.perf_counter() - t0
            name = stem(alpha, era)
            booster.save_model(models_dir / f"{name}.txt")
            write_card(models_dir, name, {
                **base, "variant": name, "purpose": purpose, "alpha": alpha,
                "params": quantile_params(alpha), "num_boost_round": rounds,
                "best_iteration": rounds, "early_stopping": es_info[alpha],
                "training_origins": {**span(origins), "step_days": 7, "horizon": HORIZON},
                "training_rows": len(train_df), "data_end": str(data.index[-1].date()),
                "trained_on": str(date.today()), "train_seconds": round(seconds, 1),
            })
            print(f"[{era}] alpha {alpha}: refit {rounds} rounds ({seconds:.0f} s) -> {name}.txt", flush=True)
        del train_df


# --- evaluation ------------------------------------------------------------------------------

def pinball(y: np.ndarray, pred: np.ndarray, q: float) -> float:
    diff = y - pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def summarize(y: np.ndarray, pred: np.ndarray) -> dict:
    p10, p50, p90 = pred[:, 0], pred[:, 1], pred[:, 2]
    mean_y = float(np.mean(y))
    return {
        "coverage_80": float(np.mean((y >= p10) & (y <= p90))),
        "below_p10": float(np.mean(y < p10)),
        "above_p90": float(np.mean(y > p90)),
        "mean_width": float(np.mean(p90 - p10)),
        "mean_width_rel": float(np.mean(p90 - p10) / mean_y),
        "pinball_q10": pinball(y, p10, 0.1),
        "pinball_q90": pinball(y, p90, 0.9),
        "pinball_q10_rel": pinball(y, p10, 0.1) / mean_y,
        "pinball_q90_rel": pinball(y, p90, 0.9) / mean_y,
        "p50_WAPE": wape(y, p50),
        "mean_actual": mean_y,
        "n_rows": int(len(y)),
    }


def evaluate(data: pd.DataFrame, origins, models_dir: Path, era: str, point_name: str) -> dict:
    feats = build_features(data, origins, horizon=HORIZON)
    point = lgb.Booster(model_file=str(models_dir / f"{point_name}.txt"))
    q10, q90 = (lgb.Booster(model_file=str(models_dir / f"{stem(a, era)}.txt")) for a in ALPHAS)
    raw = raw_quantile_frame(feats, point, q10, q90, "raw")
    pred = np.clip(np.sort(raw, axis=1), 0.0, None)  # = predict_quantile_frame, keeping `raw` for the crossing rate
    y = feats["target"].to_numpy(dtype=np.float64)
    out = summarize(y, pred)
    out["crossing_q10_gt_q90"] = float(np.mean(raw[:, 0] > raw[:, 2]))
    out["crossing_p50_outside"] = float(np.mean((raw[:, 1] < raw[:, 0]) | (raw[:, 1] > raw[:, 2])))
    out["crossing_any"] = float(np.mean((raw[:, 0] > raw[:, 2]) | (raw[:, 1] < raw[:, 0]) | (raw[:, 1] > raw[:, 2])))
    rows = pd.DataFrame({"h": feats["h"].astype(int), "store": feats["store"].astype(int),
                         "item": feats["item"].astype(int), "origin": feats["origin"], "date": feats["date"],
                         "y": y, "p10": pred[:, 0], "p50": pred[:, 1], "p90": pred[:, 2]})
    rows["covered"] = (rows["y"] >= rows["p10"]) & (rows["y"] <= rows["p90"])
    rows["width"] = rows["p90"] - rows["p10"]
    by_store = rows.groupby("store").agg(coverage=("covered", "mean"), width=("width", "mean"), y=("y", "mean"))
    by_store["width"] = by_store["width"] / by_store["y"]
    return {"summary": out, "rows": rows, "by_h": rows.groupby("h")["covered"].mean(),
            "by_store": by_store[["coverage", "width"]]}


def main(path: Path, models_dir: Path, report_dir: Path, max_rounds: int, eval_only: bool) -> None:
    wide = to_wide(load_sales(path))
    assert wide.index[-1] == TEST_END, f"data ends {wide.index[-1].date()}, expected {TEST_END.date()}"
    t_start = time.perf_counter()
    if not eval_only:
        train_all(wide, models_dir, max_rounds)
    train_minutes = (time.perf_counter() - t_start) / 60

    cards = {(a, e): read_card(models_dir, stem(a, e)) for a in ALPHAS for e in ("val", "test", "serve")}

    # Evaluation. Features at each origin use only sales <= origin (build_features); targets come from the data.
    trainval = wide.loc[:DEFAULT_SPLIT.valid_end]
    val_origins = rolling_origins(DEFAULT_SPLIT.train_end, DEFAULT_SPLIT.valid_end, HORIZON, step=7)
    test_origins = rolling_origins(DEFAULT_SPLIT.valid_end, TEST_END, HORIZON, step=7)
    res = {
        "validation": evaluate(trainval, val_origins, models_dir, "val", POINT_MODELS["validation"]),
        "test": evaluate(wide, test_origins, models_dir, "test", POINT_MODELS["test"]),
    }
    # Check: p50 reproduces the point models' recorded WAPE (days 1-30), when the records exist.
    choice_path, test_card_path = models_dir / "final_choice.json", models_dir / "lgbm_raw_test.json"
    if choice_path.exists():
        rec = json.loads(choice_path.read_text(encoding="utf-8"))["validation_metrics"]["days_1_30"]["WAPE"]
        assert np.isclose(res["validation"]["summary"]["p50_WAPE"], rec, rtol=1e-6), "validation p50 differs"
    if test_card_path.exists():
        rec = json.loads(test_card_path.read_text(encoding="utf-8"))["reproduced_test_wape_days_1_30"]
        assert abs(res["test"]["summary"]["p50_WAPE"] - rec) < 1e-6, "test p50 differs from lgbm_raw_test"

    for name, r in res.items():
        s = r["summary"]
        print(f"[{name}] coverage {s['coverage_80']:.1%}, below {s['below_p10']:.1%}, above {s['above_p90']:.1%}, "
              f"width {s['mean_width']:.2f} ({s['mean_width_rel']:.1%}), crossing {s['crossing_any']:.2%}")

    # Cards: add the metrics.
    for (alpha, era), card in cards.items():
        q = TAG[alpha]
        per_alpha = lambda s: {"pinball": s[f"pinball_{q}"], "pinball_rel": s[f"pinball_{q}_rel"],  # noqa: E731
                               "share_below" if alpha == 0.1 else "share_above":
                               s["below_p10"] if alpha == 0.1 else s["above_p90"]}
        sv, st = res["validation"]["summary"], res["test"]["summary"]
        if era == "val":
            card["metrics"] = {"validation": {**per_alpha(sv), "interval": sv}}
        elif era == "test":
            card["metrics"] = {"test": {**per_alpha(st), "interval": st}}
        else:
            card["expected_accuracy"] = "the test-era model's test metrics (reports/intervals.md)"
            card["metrics"] = {"test_same_configuration": {**per_alpha(st), "interval": st}}
        card["evaluation_origins"] = {"validation": {"first": str(val_origins[0].date()), "n": len(val_origins)},
                                      "test": {"first": str(test_origins[0].date()), "n": len(test_origins)}}
        write_card(models_dir, stem(alpha, era), card)

    write_figure(res, wide, report_dir)
    write_report(res, cards, path, report_dir, train_minutes, eval_only, val_origins, test_origins)


def write_figure(res: dict, wide: pd.DataFrame, report_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    for name, color, lw in (("validation", MUTED, 1.5), ("test", ACCENT, 2)):
        by_h = res[name]["by_h"]
        ax.plot(by_h.index, by_h.values, color=color, linewidth=lw, marker="o", markersize=3, label=name.capitalize())
    ax.axhline(0.8, color=INK, linewidth=0.8, linestyle="--", label="80% target")
    style(ax, "Coverage of [p10, p90] by horizon day", "Coverage")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0.6, 1.0)
    ax.set_xlabel("Horizon day h", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    ax = axes[1]
    store, item = EXAMPLE_SERIES
    rows = res["test"]["rows"]
    first = rows["origin"].min()
    band = rows[(rows["store"] == store) & (rows["item"] == item) & (rows["origin"] == first)].sort_values("h")
    hist = wide.loc[first - 59 * DAY: band["date"].max(), (store, item)]
    ax.fill_between(band["date"], band["p10"], band["p90"], color=ACCENT, alpha=0.18, linewidth=0, label="p10-p90")
    ax.plot(band["date"], band["p50"], color=ACCENT, linewidth=2, label="p50 (point forecast)")
    ax.plot(hist.index, hist.values, color=INK, linewidth=1, label="Actual sales")
    ax.axvline(first, color=MUTED, linewidth=0.8, linestyle=":")
    style(ax, f"Store {store}, item {item}: forecast from {first.date()} (test)", "Units per day")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.tick_params(axis="x", labelsize=8)
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "09_intervals.png", dpi=130)
    plt.close(fig)


def write_report(res, cards, path, report_dir, train_minutes, eval_only, val_origins, test_origins) -> None:
    sv, st = res["validation"]["summary"], res["test"]["summary"]

    def row(label, key, fmt):
        return f"| {label} | {fmt(sv[key])} | {fmt(st[key])} |"

    pct = lambda v: f"{v:.1%}"  # noqa: E731
    pct2 = lambda v: f"{v:.2%}"  # noqa: E731
    units = lambda v: f"{v:.2f}"  # noqa: E731
    es = {a: cards[(a, "val")]["early_stopping"] for a in ALPHAS}
    by_h = pd.DataFrame({"val": res["validation"]["by_h"], "test": res["test"]["by_h"]})
    by_store = res["validation"]["by_store"].add_suffix("_val").join(res["test"]["by_store"].add_suffix("_test"))
    seconds = {(a, e): cards[(a, e)]["train_seconds"] for a in ALPHAS for e in ("val", "test", "serve")}
    total_min = (sum(seconds.values()) + sum(es[a]["seconds"] for a in ALPHAS)) / 60

    lines = [
        "# Prediction intervals: p10 / p50 / p90",
        "",
        f"Source file: `{path.name}`. Generated by `scripts/train_quantiles.py`.",
        "",
        "**Method.** p10 and p90 come from two LightGBM models with the quantile (pinball) objective, alpha 0.1 "
        "and 0.9, on the same features and weekly training origins as the point model. p50 is the point "
        "forecast of the same era (the Poisson model): `lgbm_raw` on validation, `lgbm_raw_test` on test, "
        "`lgbm_serve` when serving. Each row's (p10, p50, p90) is sorted, so crossing quantiles cannot reach "
        "a user, and clipped at 0. The interval [p10, p90] is a nominal 80% interval for daily sales.",
        "",
        "**Settings, fixed up front (not tuned).** `lgbm_model.DEFAULT_PARAMS` with objective `quantile`, "
        "metric `quantile`, learning_rate 0.1 (chosen to keep training time manageable), early stopping "
        f"{EARLY_STOPPING_ROUNDS} rounds on the last {N_EARLY_STOP_ORIGINS} training origins, cap "
        f"{es[0.1]['max_rounds']} rounds. The rounds found in the validation-era early-stopping run are reused, "
        "unchanged, for the test-era and serving refits.",
        "",
        "**Evaluation.** "
        f"Validation: {len(val_origins)} weekly origins {val_origins[0].date()} .. {val_origins[-1].date()}; "
        f"test: {len(test_origins)} weekly origins {test_origins[0].date()} .. {test_origins[-1].date()}; "
        "each forecasting 30 days for every series, pooled over origins, series and days as in `backtest.py`. "
        "Features at each origin use only sales up to that origin. "
        "Coverage counts p10 <= actual <= p90.",
        "",
        "**Test numbers were computed once**, with every setting fixed in advance; nothing was changed after "
        "seeing them. The script checks that p50 reproduces the point models' recorded WAPE "
        f"(validation {sv['p50_WAPE']:.2%}, test {st['p50_WAPE']:.2%}).",
        "",
        "## Interval quality, days 1-30",
        "",
        "| Metric | Validation | Test |",
        "|---|---|---|",
        row("Coverage of [p10, p90] (target 80%)", "coverage_80", pct),
        row("Share below p10 (target ~10%)", "below_p10", pct),
        row("Share above p90 (target ~10%)", "above_p90", pct),
        row("Mean width p90 - p10 (units)", "mean_width", units),
        row("Mean width / mean actual", "mean_width_rel", pct),
        row("Pinball loss q0.1 (units)", "pinball_q10", lambda v: f"{v:.3f}"),
        row("Pinball loss q0.1 / mean actual", "pinball_q10_rel", pct2),
        row("Pinball loss q0.9 (units)", "pinball_q90", lambda v: f"{v:.3f}"),
        row("Pinball loss q0.9 / mean actual", "pinball_q90_rel", pct2),
        row("Crossing before sorting: q10 > q90", "crossing_q10_gt_q90", pct2),
        row("Crossing before sorting: p50 outside [q10, q90]", "crossing_p50_outside", pct2),
        row("Crossing before sorting: any", "crossing_any", pct2),
        row("Mean actual (units per series-day)", "mean_actual", units),
        row("p50 WAPE (point model)", "p50_WAPE", pct2),
        "",
        "Pinball loss is computed on the final (sorted, clipped) p10 and p90.",
        "",
        "![Coverage by horizon day and an example band](figures/09_intervals.png)",
        "",
        f"Right panel: store {EXAMPLE_SERIES[0]}, item {EXAMPLE_SERIES[1]} (chosen before any result was seen), "
        "forecast from the first test origin.",
        "",
        "## Coverage by horizon day",
        "",
        "| h | Validation | Test |",
        "|---|---|---|",
        *[f"| {h} | {r.val:.1%} | {r.test:.1%} |" for h, r in by_h.iterrows()],
        "",
        "## Coverage by store, days 1-30",
        "",
        "| Store | Coverage, validation | Coverage, test | Width / mean actual, validation | Width / mean actual, test |",
        "|---|---|---|---|---|",
        *[f"| {s} | {r.coverage_val:.1%} | {r.coverage_test:.1%} | {r.width_val:.1%} | {r.width_test:.1%} |"
          for s, r in by_store.iterrows()],
        "",
        "## Training",
        "",
        "| Model | Training origins | Last target | Rounds | Train time |",
        "|---|---|---|---|---|",
        *[f"| `{stem(a, e)}` | {cards[(a, e)]['training_origins']['first']} .. "
          f"{cards[(a, e)]['training_origins']['last']} ({cards[(a, e)]['training_origins']['n_origins']}) | "
          f"{cards[(a, e)]['training_origins']['last_target_date']} | {cards[(a, e)]['num_boost_round']} | "
          f"{seconds[(a, e)]:.0f} s |" for e in ("val", "test", "serve") for a in ALPHAS],
        "",
        "| Alpha | Early-stopping fit origins | Stop origins | best_iteration | Rounds trained | Early stopping triggered | Time |",
        "|---|---|---|---|---|---|---|",
        *[f"| {a} | {es[a]['fit_origins']['first']} .. {es[a]['fit_origins']['last']} ({es[a]['fit_origins']['n_origins']}) | "
          f"{es[a]['early_stopping_origins']['first']} .. {es[a]['early_stopping_origins']['last']} "
          f"({es[a]['early_stopping_origins']['n_origins']}) | {es[a]['best_iteration']} | {es[a]['rounds_trained']} | "
          f"{'yes' if es[a]['triggered'] else 'no (hit the cap)'} | {es[a]['seconds']:.0f} s |" for a in ALPHAS],
        "",
        f"{es[0.1]['dropped_to_avoid_overlap']} origins between the fit and stop sets were dropped so they share "
        f"no target dates. Total training time {total_min:.0f} min (8 fits; shared CPU). "
        "Validation-era and test-era models are built from data up to 2017-09-30 only; the serving models use all "
        "data to 2017-12-31 and have no held-out evaluation (expect the test-era numbers).",
        "",
        "Model files: `models/lgbm_q10_{val,test,serve}.txt`, `models/lgbm_q90_{val,test,serve}.txt` (gitignored), "
        "each with a JSON card. `demandiq.intervals.forecast_quantiles()` serves the `_serve` models.",
    ]
    report_dir.mkdir(parents=True, exist_ok=True)
    out = report_dir / "intervals.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out} and {report_dir / 'figures' / '09_intervals.png'}"
          + ("" if eval_only else f" (training took {train_minutes:.0f} min)"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--max-rounds", type=int, default=QUANTILE_MAX_ROUNDS, help="dry runs only")
    parser.add_argument("--eval-only", action="store_true", help="evaluate the saved models; no training")
    args = parser.parse_args()
    main(args.path, args.models_dir, args.report_dir, args.max_rounds, args.eval_only)
