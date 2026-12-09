"""Save the exact model that scripts/evaluate_test.py scored, for later test-period analyses.

Usage: python scripts/train_test_model.py [path/to/train.csv]
Reads models/final_choice.json. Writes models/lgbm_raw_test.txt (gitignored) and its card
models/lgbm_raw_test.json.

evaluate_test.py refit the final configuration on every training origin whose targets are on
or before 2017-09-30, scored it once, and did not save it. This script repeats that refit
(same data cut, origins, parameters and rounds; deterministic=True makes it reproducible) so
the prediction-interval report and the inventory simulation can use the same model on the
test period. As a reproducibility check it recomputes the days 1-30 test WAPE and asserts it
matches reports/test_results.md. Nothing is chosen or tuned from that number.
"""
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from demandiq.backtest import backtest, to_wide  # noqa: E402
from demandiq.data import DEFAULT_PATH, load_sales  # noqa: E402
from demandiq.features import build_features, training_origins  # noqa: E402
from demandiq.lgbm_model import fit_lgbm, make_forecaster, model_params  # noqa: E402
from demandiq.split import DEFAULT_SPLIT, rolling_origins  # noqa: E402

HORIZON = 30
TRAIN_FIRST = "2014-04-01"  # as in evaluate_test.py
MODELS = ROOT / "models"
NAME = "lgbm_raw_test"


def main(path: Path) -> None:
    choice = json.loads((MODELS / "final_choice.json").read_text(encoding="utf-8"))
    mode, params, rounds = choice["target_mode"], choice["params"], choice["num_boost_round"]

    wide = to_wide(load_sales(path))
    trainval = wide.loc[:DEFAULT_SPLIT.valid_end]  # never reads a test date for training
    origins = training_origins(trainval, TRAIN_FIRST, DEFAULT_SPLIT.valid_end, horizon=HORIZON)
    train_df = build_features(trainval, origins, horizon=HORIZON)
    print(f"Origins {origins[0].date()} .. {origins[-1].date()} ({len(origins)}), "
          f"last target {train_df['date'].max().date()}", flush=True)
    t0 = time.perf_counter()
    booster, _ = fit_lgbm(train_df, None, mode, params, num_boost_round=rounds)
    seconds = time.perf_counter() - t0
    print(f"Trained in {seconds:.0f} s", flush=True)

    # Reproducibility check against the one-time test report (no decision depends on it).
    test_origins = rolling_origins(DEFAULT_SPLIT.valid_end, wide.index[-1], HORIZON, step=7)
    res = backtest(wide, {"m": make_forecaster(booster, mode)}, test_origins, horizon=HORIZON)
    wape_30 = float(res.loc[res["horizon_days"] == HORIZON, "WAPE"].iloc[0])
    report = (ROOT / "reports" / "test_results.md").read_text(encoding="utf-8")
    recorded = float(re.search(r"\| LightGBM final \([^)]*\) \| ([\d.]+)% \|", report).group(1)) / 100
    print(f"Test WAPE days 1-30: {wape_30:.4%} (report: {recorded:.2%})")
    assert abs(wape_30 - recorded) < 5e-5, "refit does not reproduce the evaluated model"

    MODELS.mkdir(exist_ok=True)
    booster.save_model(MODELS / f"{NAME}.txt")
    card = {
        "model": "LightGBM",
        "variant": NAME,
        "purpose": "the final configuration refit on data to 2017-09-30: the model scored in reports/test_results.md",
        "based_on": choice["chosen"],
        "lightgbm_version": lgb.__version__,
        "target_mode": mode,
        "params": model_params(mode, params),
        "num_boost_round": rounds,
        "training_origins": {"first": str(origins[0].date()), "last": str(origins[-1].date()),
                             "n_origins": len(origins)},
        "last_target_date": str(train_df["date"].max().date()),
        "reproduced_test_wape_days_1_30": round(wape_30, 6),
        "trained_on": str(date.today()),
        "train_seconds": round(seconds, 1),
    }
    (MODELS / f"{NAME}.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote models/{NAME}.txt and .json")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH)
