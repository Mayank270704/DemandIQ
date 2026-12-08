"""LightGBM on the origin-based features (see demandiq.features).

Two ways to set up the target:

- "raw":   label = sales on the target date, Poisson objective. The model predicts units
           directly; the Poisson loss suits non-negative counts whose variance grows with level.
- "ratio": label = sales / mean_28 (sales relative to the series' recent level), L2 objective.
           The model learns a scale-free shape; predictions are multiplied back by mean_28.
           Rows with mean_28 == 0 have no defined ratio: they are left out of training and
           predicted as 0.

One global model covers every store, item and horizon; store and item are categorical.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .baselines import Forecaster
from .features import FEATURE_COLUMNS, build_features

FEATURES = ["store", "item", *FEATURE_COLUMNS]
CATEGORICAL = ["store", "item"]
TARGET_MODES = ("raw", "ratio")
OBJECTIVES = {"raw": "poisson", "ratio": "regression"}

DEFAULT_PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,  # LightGBM docs: needed alongside deterministic for repeatable results
    "verbose": -1,
}
EARLY_STOPPING_ROUNDS = 100
MAX_BOOST_ROUND = 3000


def _check_mode(target_mode: str) -> None:
    if target_mode not in TARGET_MODES:
        raise ValueError(f"target_mode must be one of {TARGET_MODES}, got {target_mode!r}")


def _dataset(df: pd.DataFrame, target_mode: str, reference: lgb.Dataset | None = None) -> lgb.Dataset:
    if target_mode == "ratio":
        df = df[df["mean_28"] > 0]
        label = df["target"] / df["mean_28"]
    else:
        label = df["target"]
    return lgb.Dataset(
        df[FEATURES],
        label=label.to_numpy(dtype=np.float64),
        categorical_feature=CATEGORICAL,
        reference=reference,
        free_raw_data=True,
    )


def model_params(target_mode: str, params: dict | None = None) -> dict:
    """DEFAULT_PARAMS, overridden by `params`, plus the objective and metric for the mode."""
    _check_mode(target_mode)
    return {**DEFAULT_PARAMS, **(params or {}), "objective": OBJECTIVES[target_mode], "metric": "l1"}


def fit_lgbm(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None,
    target_mode: str,
    params: dict | None = None,
    num_boost_round: int = MAX_BOOST_ROUND,
) -> tuple[lgb.Booster, int]:
    """Train one model and return (booster, best_iteration).

    With valid_df: early stopping on valid_df (l1, 100 rounds patience), up to num_boost_round.
    With valid_df=None: exactly num_boost_round rounds, no early stopping (used for the refit).
    In "ratio" mode the l1 metric is measured on the ratio, not on units.
    """
    full_params = model_params(target_mode, params)
    train_set = _dataset(train_df, target_mode)
    if valid_df is None:
        booster = lgb.train(full_params, train_set, num_boost_round=num_boost_round)
        return booster, num_boost_round

    valid_set = _dataset(valid_df, target_mode, reference=train_set)
    booster = lgb.train(
        full_params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=[valid_set],
        valid_names=["early_stop"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False)],
    )
    return booster, booster.best_iteration


def predict_raw(booster: lgb.Booster, df: pd.DataFrame) -> np.ndarray:
    """The booster's own output: units in "raw" mode, the ratio to mean_28 in "ratio" mode."""
    num_iteration = booster.best_iteration if booster.best_iteration > 0 else None
    return booster.predict(df[FEATURES], num_iteration=num_iteration)


def predict_lgbm(booster: lgb.Booster, df: pd.DataFrame, target_mode: str) -> np.ndarray:
    """Sales predictions in units, clipped at 0."""
    _check_mode(target_mode)
    pred = np.clip(predict_raw(booster, df), 0.0, None)
    if target_mode == "ratio":
        pred = pred * df["mean_28"].to_numpy(dtype=np.float64)
    return pred


def make_forecaster(booster: lgb.Booster, target_mode: str) -> Forecaster:
    """Wrap a trained booster as a backtest.py Forecaster: (history, horizon) -> (horizon, series).

    Features are built at the last date of `history`, so the model sees exactly what the
    backtest hands it, and can be scored by backtest() alongside the baselines.
    """
    _check_mode(target_mode)

    def _fc(history: pd.DataFrame, horizon: int) -> np.ndarray:
        feats = build_features(history, [history.index[-1]], horizon=horizon, with_target=False)
        pred = predict_lgbm(booster, feats, target_mode)  # rows: series > h
        return pred.reshape(history.shape[1], horizon).T

    return _fc
