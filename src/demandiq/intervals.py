"""Prediction intervals: daily p10 / p50 / p90 forecasts for one store-item series.

Contract (agreed before implementation; demandiq.inventory, api/main.py and app/dashboard.py rely on it)
-------------------------------------------------------------------------------------------------------
- p10 and p90 come from two LightGBM models with objective "quantile" (alpha 0.1 and 0.9), trained
  on the same features and training origins as the final point model (scripts/train_quantiles.py).
- p50 is the final point forecast from demandiq.forecast (the served Poisson model). It is the
  central estimate; there is no separately trained median model.
- Crossing quantiles are fixed by sorting each row's (p10, p50, p90); all values are clipped at 0.
- Model files (gitignored) and their JSON cards (committed):
    serving   models/lgbm_q10_serve.txt, models/lgbm_q90_serve.txt   data to 2017-12-31 (the default here)
    test era  models/lgbm_q10_test.txt,  models/lgbm_q90_test.txt    data to 2017-09-30, used to score the test period
  The matching test-era point model is models/lgbm_raw_test.txt (scripts/train_test_model.py).
- Data and the point model come from demandiq.forecast, so forecast.configure() applies here too.
  Only sales on dates <= origin are used, exactly as in forecast.forecast().
"""
from __future__ import annotations

import threading
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import forecast as fc
from .features import MIN_HISTORY, build_features
from .lgbm_model import CATEGORICAL, DEFAULT_PARAMS, EARLY_STOPPING_ROUNDS, FEATURES, predict_lgbm

QUANTILES = (0.1, 0.5, 0.9)
SERVE_MODELS = {0.1: "lgbm_q10_serve", 0.9: "lgbm_q90_serve"}
TEST_MODELS = {0.1: "lgbm_q10_test", 0.9: "lgbm_q90_test"}

QUANTILE_LEARNING_RATE = 0.1  # fixed up front (not tuned) to keep training time manageable
QUANTILE_MAX_ROUNDS = 6000

_lock = threading.Lock()
_paths: dict[float, Path | None] = {0.1: None, 0.9: None}  # None = models/<SERVE_MODELS[alpha]>.txt
_boosters: dict[float, lgb.Booster] = {}


# --- configuration -------------------------------------------------------------------------

def configure(q10_path: str | Path | None = None, q90_path: str | Path | None = None) -> None:
    """Use other quantile model files (tests use this) and clear the cache. None = the serving default."""
    with _lock:
        _paths[0.1] = Path(q10_path) if q10_path is not None else None
        _paths[0.9] = Path(q90_path) if q90_path is not None else None
        _boosters.clear()


def model_path(alpha: float) -> Path:
    """The model file used for quantile `alpha` (0.1 or 0.9)."""
    return _paths[alpha] if _paths[alpha] is not None else fc.MODELS_DIR / f"{SERVE_MODELS[alpha]}.txt"


# --- training (used by scripts/train_quantiles.py and the tests) ----------------------------

def quantile_params(alpha: float, params: dict | None = None) -> dict:
    """DEFAULT_PARAMS with learning_rate 0.1, overridden by `params`, plus the quantile objective."""
    return {**DEFAULT_PARAMS, "learning_rate": QUANTILE_LEARNING_RATE, **(params or {}),
            "objective": "quantile", "alpha": alpha, "metric": "quantile"}


def _dataset(df: pd.DataFrame, reference: lgb.Dataset | None = None) -> lgb.Dataset:
    return lgb.Dataset(df[FEATURES], label=df["target"].to_numpy(dtype=np.float64),
                       categorical_feature=CATEGORICAL, reference=reference, free_raw_data=True)


def fit_quantile(train_df: pd.DataFrame, valid_df: pd.DataFrame | None, alpha: float,
                 params: dict | None = None,
                 num_boost_round: int = QUANTILE_MAX_ROUNDS) -> tuple[lgb.Booster, int]:
    """Train one quantile model on units and return (booster, best_iteration).

    With valid_df: early stopping on valid_df (quantile loss, 100 rounds patience), up to
    num_boost_round. With valid_df=None: exactly num_boost_round rounds (the refit).
    """
    full_params = quantile_params(alpha, params)
    train_set = _dataset(train_df)
    if valid_df is None:
        return lgb.train(full_params, train_set, num_boost_round=num_boost_round), num_boost_round
    booster = lgb.train(
        full_params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=[_dataset(valid_df, reference=train_set)],
        valid_names=["early_stop"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False)],
    )
    return booster, booster.best_iteration


# --- prediction ------------------------------------------------------------------------------

def raw_quantile_frame(feats: pd.DataFrame, point_booster, q10_booster, q90_booster,
                       target_mode: str = "raw") -> np.ndarray:
    """(n_rows, 3) [q10, p50, q90] before sorting: the quantile models' own output and the
    point forecast (in units, clipped at 0). Used to measure how often quantiles cross."""
    x = feats[FEATURES]
    return np.column_stack([
        np.asarray(q10_booster.predict(x), dtype=np.float64),
        np.asarray(predict_lgbm(point_booster, feats, target_mode), dtype=np.float64),
        np.asarray(q90_booster.predict(x), dtype=np.float64),
    ])


def predict_quantile_frame(feats: pd.DataFrame, point_booster, q10_booster, q90_booster,
                           target_mode: str = "raw") -> np.ndarray:
    """Vectorised predictions for build_features rows: an (n_rows, 3) array [p10, p50, p90],
    sorted within each row and clipped at 0. Used by forecast_quantiles(), the interval
    evaluation and the inventory simulation."""
    raw = raw_quantile_frame(feats, point_booster, q10_booster, q90_booster, target_mode)
    return np.clip(np.sort(raw, axis=1), 0.0, None)


def _get_quantile_boosters() -> tuple[lgb.Booster, lgb.Booster]:
    with _lock:
        for alpha in (0.1, 0.9):
            if alpha not in _boosters:
                path = model_path(alpha)
                if not path.exists():
                    raise FileNotFoundError(
                        f"Quantile model file not found at {path}. Train it with "
                        "'python scripts/train_quantiles.py'."
                    )
                _boosters[alpha] = lgb.Booster(model_file=str(path))
        return _boosters[0.1], _boosters[0.9]


def forecast_quantiles(store: int, item: int, origin=None, horizon: int = 30,
                       quantiles: tuple[float, ...] = QUANTILES) -> list[dict]:
    """[{"date": "YYYY-MM-DD", "p10": float, "p50": float, "p90": float}, ...]: `horizon` entries
    for origin+1 .. origin+horizon, full precision (the API rounds). origin defaults to
    forecast.data_end(). Only quantiles == (0.1, 0.5, 0.9) is supported (ValueError otherwise).

    Errors as in demandiq.forecast: ValueError, UnknownSeriesError, and FileNotFoundError when a
    model file is missing (the message says to run python scripts/train_quantiles.py).
    """
    if tuple(float(q) for q in quantiles) != QUANTILES:
        raise ValueError(f"only quantiles {QUANTILES} are supported, got {tuple(quantiles)}")
    if not 1 <= horizon <= fc.MAX_FORECAST_HORIZON:
        raise ValueError(f"horizon must be between 1 and {fc.MAX_FORECAST_HORIZON}, got {horizon}")
    wide = fc._get_wide()
    key = fc._check_series(wide, store, item)
    origin_ts = fc._to_date(wide, origin, "origin")
    n_history = wide.index.get_loc(origin_ts) + 1
    if n_history < MIN_HISTORY:
        raise ValueError(
            f"origin {origin_ts.date()} has {n_history} days of history; at least {MIN_HISTORY} "
            f"are needed (earliest valid origin: "
            f"{wide.index[MIN_HISTORY - 1].date() if len(wide) >= MIN_HISTORY else 'none'})"
        )
    point, target_mode = fc._get_booster()
    q10, q90 = _get_quantile_boosters()

    # The leakage rule, as in forecast.forecast(): cut the data at the origin first.
    history = wide.loc[:origin_ts]
    feats = build_features(history, [origin_ts], horizon=horizon, with_target=False)
    rows = feats[(feats["store"] == key[0]) & (feats["item"] == key[1])].sort_values("h")
    pred = predict_quantile_frame(rows, point, q10, q90, target_mode)
    return [
        {"date": pd.Timestamp(d).strftime("%Y-%m-%d"), "p10": float(a), "p50": float(b), "p90": float(c)}
        for d, (a, b, c) in zip(rows["date"], pred)
    ]
