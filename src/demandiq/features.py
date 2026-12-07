"""Leakage-safe features for direct, origin-based forecasting.

Setup
-----
For a forecast origin ``o`` (the last day of known sales), a series ``s = (store, item)``
and a horizon ``h`` in 1..H, we predict sales on the target date ``d = o + h``.
One model learns from rows built at many origins, for all series and all horizons,
with ``h`` as a feature. This is "direct" multi-horizon forecasting: no recursion and
no predicted values fed back in.

Leakage rule
------------
Every feature uses only sales on dates <= o. The calendar features describe ``d`` itself,
which is known in advance. The last-year features look back from ``d``. The latest date
they touch is ``d - 361`` (from ``ly_mean_7``), which is still <= o for any h <= 361.

History needed
--------------
The furthest look-back is the 28-day window ending at ``o - 364``, which starts at
``o - 391``. We require 364 + 91 = 455 days up to and including the origin, which covers
that with a margin.

Implementation
--------------
Everything is computed on the wide matrix (rows = consecutive days, columns = series).
A cumulative sum turns every rolling-window mean into two array lookups. Point lookups
(``ly_sales``, ``target``) use fancy indexing with (origin x horizon) position arrays.
No Python loop runs over series, and the loops over window lengths are tiny.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .split import rolling_origins

MIN_HISTORY = 364 + 91  # days of data up to and including the origin
MAX_HORIZON = 361       # beyond this, ly_mean_7 would read dates after the origin

KEY_COLUMNS = ["origin", "date", "store", "item", "h"]
CALENDAR_COLUMNS = ["day_of_week", "month", "day_of_year", "is_weekend"]
FEATURE_COLUMNS = [
    "h",
    *CALENDAR_COLUMNS,
    "mean_7",
    "mean_28",
    "mean_91",
    "weekday_mean_4w",
    "ly_sales",
    "ly_mean_7",
    "yoy_growth",
    "ly_seasonal_ratio",
    "level_x_shape",
]


def _check_wide(wide: pd.DataFrame) -> None:
    if not isinstance(wide.index, pd.DatetimeIndex):
        raise TypeError("wide must be indexed by date (use demandiq.backtest.to_wide)")
    if not isinstance(wide.columns, pd.MultiIndex) or wide.columns.nlevels != 2:
        raise TypeError("wide columns must be a (store, item) MultiIndex (use demandiq.backtest.to_wide)")
    if len(wide) > 1 and not (np.diff(wide.index.to_numpy()) == np.timedelta64(1, "D")).all():
        raise ValueError("wide must have one row per consecutive day, sorted, with no gaps")


def _window_sum(csum: np.ndarray, end: np.ndarray, length: int) -> np.ndarray:
    """Sum over `length` days ending at row position `end` (inclusive). csum has a leading zero row."""
    return csum[end + 1] - csum[end + 1 - length]


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, with NaN where den == 0 (LightGBM treats NaN as missing)."""
    num, den = np.broadcast_arrays(num, den)
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=den != 0)
    return out


def build_features(
    wide: pd.DataFrame,
    origins: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    horizon: int = 30,
    with_target: bool = True,
) -> pd.DataFrame:
    """One row per (origin, series, h). Every feature is computed only from sales on dates <= origin.

    Rows are ordered by origin, then series (in `wide` column order), then h.
    Ratio features are NaN where their denominator is zero.
    """
    _check_wide(wide)
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"horizon must be between 1 and {MAX_HORIZON}, got {horizon}")
    origins = pd.DatetimeIndex(origins)
    if len(origins) == 0:
        raise ValueError("origins is empty")

    pos = wide.index.get_indexer(origins)
    if (pos < 0).any():
        bad = origins[pos < 0]
        raise ValueError(f"{len(bad)} origin(s) are not dates in wide, e.g. {bad[0].date()}")
    short = pos + 1 < MIN_HISTORY
    if short.any():
        raise ValueError(
            f"{short.sum()} origin(s) lack {MIN_HISTORY} days of history (364 + 91), "
            f"e.g. {origins[short][0].date()}. The earliest valid origin is "
            f"{wide.index[MIN_HISTORY - 1].date() if len(wide) >= MIN_HISTORY else 'none (data too short)'}."
        )
    if with_target and pos.max() + horizon >= len(wide):
        raise ValueError(
            f"with_target=True but origin {wide.index[pos.max()].date()} + {horizon} days "
            f"goes past the last date in wide ({wide.index[-1].date()})"
        )

    values = wide.to_numpy(dtype=np.float64)
    if np.isnan(values).any():
        raise ValueError("wide contains NaN; fill missing days first (to_wide fills them with 0)")
    n_dates, n_series = values.shape
    n_origins = len(origins)
    csum = np.vstack([np.zeros((1, n_series)), np.cumsum(values, axis=0)])

    hs = np.arange(1, horizon + 1)
    target_pos = pos[:, None] + hs[None, :]  # (origins, H); only read directly for the target

    # --- recent level at the origin: (origins, series) ---
    mean = {L: _window_sum(csum, pos, L) / L for L in (7, 28, 91)}

    # --- same weekday as d over the 4 weeks ending at o ---
    # d = o + h, so the most recent day <= o with d's weekday is o - k with k = (-h) mod 7.
    # Compute all 7 offsets once: (origins, 7, series), then pick one per horizon.
    lags = np.arange(7)[:, None] + 7 * np.arange(4)[None, :]           # (7, 4)
    by_offset = values[pos[:, None, None] - lags[None]].mean(axis=2)   # (origins, 7, series)
    weekday_mean_4w = by_offset[:, (-hs) % 7, :]                       # (origins, H, series)

    # --- last year: (origins, H, series) ---
    ly_sales = values[target_pos - 364]
    ly_mean_7 = _window_sum(csum, target_pos - 361, 7) / 7             # d-367 .. d-361
    recent_28 = _window_sum(csum, pos, 28)                             # 28 days ending at o
    ly_28 = _window_sum(csum, pos - 364, 28)                           # 28 days ending at o-364
    yoy_growth = _safe_div(recent_28, ly_28)
    ly_seasonal_ratio = _safe_div(ly_sales, (ly_28 / 28)[:, None, :])
    level_x_shape = mean[28][:, None, :] * ly_seasonal_ratio

    def per_row(a: np.ndarray, dtype=np.float32) -> np.ndarray:
        """(origins, series) or (origins, H, series) -> flat, ordered origin > series > h."""
        if a.ndim == 2:
            a = a[:, None, :]
        a = np.broadcast_to(a, (n_origins, horizon, n_series))
        return a.transpose(0, 2, 1).astype(dtype).ravel()

    def per_origin_h(a: np.ndarray, dtype) -> np.ndarray:
        """(origins, H) -> flat, repeated across series."""
        return np.broadcast_to(a[:, None, :], (n_origins, n_series, horizon)).astype(dtype).ravel()

    def series_category(level: int) -> pd.Categorical:
        cat = pd.Categorical(wide.columns.get_level_values(level))
        codes = np.broadcast_to(cat.codes[None, :, None], (n_origins, n_series, horizon)).ravel()
        return pd.Categorical.from_codes(codes, categories=cat.categories)

    origin_dates = origins.to_numpy()
    target_dates = origin_dates[:, None] + hs[None, :] * np.timedelta64(1, "D")  # (origins, H)
    cal = pd.DatetimeIndex(target_dates.ravel())
    dow = cal.day_of_week.to_numpy().reshape(n_origins, horizon)

    out = {
        "origin": np.repeat(origin_dates, n_series * horizon),
        "date": per_origin_h(target_dates, target_dates.dtype),
        "store": series_category(0),
        "item": series_category(1),
        "h": np.tile(hs, n_origins * n_series).astype(np.int16),
        "day_of_week": per_origin_h(dow, np.int8),
        "month": per_origin_h(cal.month.to_numpy().reshape(n_origins, horizon), np.int8),
        "day_of_year": per_origin_h(cal.day_of_year.to_numpy().reshape(n_origins, horizon), np.int16),
        "is_weekend": per_origin_h(dow >= 5, np.int8),
        "mean_7": per_row(mean[7]),
        "mean_28": per_row(mean[28]),
        "mean_91": per_row(mean[91]),
        "weekday_mean_4w": per_row(weekday_mean_4w),
        "ly_sales": per_row(ly_sales),
        "ly_mean_7": per_row(ly_mean_7),
        "yoy_growth": per_row(yoy_growth),
        "ly_seasonal_ratio": per_row(ly_seasonal_ratio),
        "level_x_shape": per_row(level_x_shape),
    }
    if with_target:
        out["target"] = per_row(values[target_pos])
    return pd.DataFrame(out)


def training_origins(
    wide: pd.DataFrame,
    first: str | pd.Timestamp,
    last: str | pd.Timestamp,
    step_days: int = 7,
    horizon: int = 30,
) -> list[pd.Timestamp]:
    """Origins first, first + step_days, ... such that origin + horizon <= last.

    So every training target (up to origin + horizon) falls on or before `last`.
    """
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    if first > last:
        raise ValueError(f"first ({first.date()}) is after last ({last.date()})")
    if first < wide.index[0] or last > wide.index[-1]:
        raise ValueError(
            f"first..last ({first.date()}..{last.date()}) must lie within the data "
            f"({wide.index[0].date()}..{wide.index[-1].date()})"
        )
    return rolling_origins(first, last, horizon, step=step_days)
