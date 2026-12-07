"""Forecast accuracy metrics.

WAPE is the headline metric: total absolute error divided by total actual sales.
It is scale-free, stable when some days have zero sales, and easy to explain
("forecasts were off by X% of volume").
"""
from __future__ import annotations

import numpy as np


def _arrays(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")
    return y_true, y_pred


def mae(y_true, y_pred) -> float:
    y_true, y_pred = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def wape(y_true, y_pred) -> float:
    y_true, y_pred = _arrays(y_true, y_pred)
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom else float("nan")


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE in percent (the original Kaggle competition metric). 0/0 counts as 0."""
    y_true, y_pred = _arrays(y_true, y_pred)
    denom = np.abs(y_true) + np.abs(y_pred)
    ratio = np.where(denom == 0, 0.0, 2 * np.abs(y_pred - y_true) / np.where(denom == 0, 1, denom))
    return float(100 * np.mean(ratio))


def bias(y_true, y_pred) -> float:
    """Total forecast minus total actual, as a share of actual. Positive means over-forecasting."""
    y_true, y_pred = _arrays(y_true, y_pred)
    denom = np.sum(y_true)
    return float((np.sum(y_pred) - denom) / denom) if denom else float("nan")


ALL_METRICS = {"WAPE": wape, "MAE": mae, "RMSE": rmse, "sMAPE": smape, "Bias": bias}


def score(y_true, y_pred) -> dict[str, float]:
    return {name: fn(y_true, y_pred) for name, fn in ALL_METRICS.items()}
