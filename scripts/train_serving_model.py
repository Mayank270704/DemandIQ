"""Refit the final model on all the data, for serving.

Usage: python scripts/train_serving_model.py [path/to/train.csv]
Reads models/final_choice.json. Writes models/lgbm_serve.txt (gitignored) and
models/lgbm_serve.json (its card).

Same configuration as the evaluated model (target mode, parameters and the fixed number of
boosting rounds from final_choice.json); only the training window grows: every weekly origin
from 2014-04-01 whose 30 targets fall on or before the last date in the data (2017-12-31).
Nothing is tuned here, and no data is held out: this model's expected accuracy is the one
measured for the same configuration in reports/test_results.md.
"""
import json
import sys
import time
from datetime import date
from pathlib import Path

import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from demandiq.backtest import to_wide  # noqa: E402
from demandiq.data import DEFAULT_PATH, load_sales  # noqa: E402
from demandiq.features import build_features, training_origins  # noqa: E402
from demandiq.lgbm_model import CATEGORICAL, FEATURES, fit_lgbm, model_params  # noqa: E402

HORIZON = 30
TRAIN_FIRST = "2014-04-01"  # same first origin as train_lgbm.py and evaluate_test.py
MODELS = ROOT / "models"
SERVE_NAME = "lgbm_serve"


def main(path: Path) -> None:
    choice = json.loads((MODELS / "final_choice.json").read_text(encoding="utf-8"))
    mode, params, rounds = choice["target_mode"], choice["params"], choice["num_boost_round"]
    print(f"Config: {choice['chosen']} ({mode}), learning_rate {params['learning_rate']}, {rounds} rounds")

    wide = to_wide(load_sales(path))
    data_end = wide.index[-1]
    origins = training_origins(wide, TRAIN_FIRST, data_end, horizon=HORIZON)
    train_df = build_features(wide, origins, horizon=HORIZON)
    last_target = train_df["date"].max()
    assert last_target <= data_end
    print(f"Origins: {origins[0].date()} .. {origins[-1].date()} ({len(origins)}), "
          f"last target {last_target.date()}, {len(train_df):,} rows", flush=True)

    t0 = time.perf_counter()
    booster, _ = fit_lgbm(train_df, None, mode, params, num_boost_round=rounds)
    seconds = time.perf_counter() - t0
    print(f"Trained in {seconds:.0f} s", flush=True)

    MODELS.mkdir(exist_ok=True)
    booster.save_model(MODELS / f"{SERVE_NAME}.txt")
    card = {
        "model": "LightGBM",
        "variant": SERVE_NAME,
        "purpose": "serving: the final configuration refit on all data; not evaluated on held-out data",
        "based_on": choice["chosen"],
        "based_on_card": choice["model_card"],
        "lightgbm_version": lgb.__version__,
        "target_mode": mode,
        "params": model_params(mode, params),
        "num_boost_round": rounds,
        "features": FEATURES,
        "categorical_features": CATEGORICAL,
        "training_origins": {
            "first": str(origins[0].date()),
            "last": str(origins[-1].date()),
            "n_origins": len(origins),
            "step_days": 7,
            "horizon": HORIZON,
        },
        "training_rows": len(train_df),
        "last_target_date": str(last_target.date()),
        "data_end": str(data_end.date()),
        "trained_on": str(date.today()),
        "train_seconds": round(seconds, 1),
        "expected_accuracy": "see reports/test_results.md (same configuration, refit on data to 2017-09-30)",
    }
    (MODELS / f"{SERVE_NAME}.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {MODELS / (SERVE_NAME + '.txt')} and {SERVE_NAME}.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH)
