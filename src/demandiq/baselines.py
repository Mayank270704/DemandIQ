"""Simple baseline forecasters.

Every model later in the project must beat these, or it is not worth its complexity.
All baselines work on a wide matrix: rows = dates (daily, contiguous), columns = series.
Each returns an array of shape (horizon, n_series) for the `horizon` days after the
last row of `history`.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

Forecaster = Callable[[pd.DataFrame, int], np.ndarray]


def naive(history: pd.DataFrame, horizon: int) -> np.ndarray:
    """Repeat the last observed day."""
    return np.tile(history.iloc[-1].to_numpy(), (horizon, 1))


def moving_average(window: int = 28) -> Forecaster:
    """Flat forecast equal to the mean of the last `window` days."""
    def _fc(history: pd.DataFrame, horizon: int) -> np.ndarray:
        return np.tile(history.iloc[-window:].mean().to_numpy(), (horizon, 1))
    _fc.__name__ = f"moving_average_{window}"
    return _fc


def seasonal_naive(season: int = 7) -> Forecaster:
    """Repeat the last full season (default: last week, so Monday copies last Monday)."""
    def _fc(history: pd.DataFrame, horizon: int) -> np.ndarray:
        last = history.iloc[-season:].to_numpy()
        reps = int(np.ceil(horizon / season))
        return np.tile(last, (reps, 1))[:horizon]
    _fc.__name__ = f"seasonal_naive_{season}"
    return _fc


def weekday_mean(weeks: int = 4) -> Forecaster:
    """For each future day, average the same weekday over the last `weeks` weeks."""
    def _fc(history: pd.DataFrame, horizon: int) -> np.ndarray:
        block = history.iloc[-7 * weeks:].to_numpy().reshape(weeks, 7, -1).mean(axis=0)
        reps = int(np.ceil(horizon / 7))
        return np.tile(block, (reps, 1))[:horizon]
    _fc.__name__ = f"weekday_mean_{weeks}w"
    return _fc


def same_day_last_year(history: pd.DataFrame, horizon: int) -> np.ndarray:
    """Sales 364 days earlier (52 weeks, so the weekday matches)."""
    if len(history) < 364:
        raise ValueError("Need at least 364 days of history")
    start = len(history) - 364
    return history.iloc[start:start + horizon].to_numpy()


def yearly_scaled_weekday(weeks: int = 4) -> Forecaster:
    """Same day last year, rescaled by recent growth (last `weeks` weeks vs. the same weeks a year earlier).

    Captures both the yearly seasonal shape and the year-over-year trend.
    """
    def _fc(history: pd.DataFrame, horizon: int) -> np.ndarray:
        n = 7 * weeks
        recent = history.iloc[-n:].sum().to_numpy()
        year_ago = history.iloc[-364 - n:-364].sum().to_numpy()
        growth = np.divide(recent, year_ago, out=np.ones_like(recent, dtype=float), where=year_ago > 0)
        return same_day_last_year(history, horizon) * growth
    _fc.__name__ = f"yearly_scaled_{weeks}w"
    return _fc


def default_baselines() -> dict[str, Forecaster]:
    return {
        "Naive (last day)": naive,
        "Moving average, 28 days": moving_average(28),
        "Seasonal naive, weekly": seasonal_naive(7),
        "Weekday mean, last 4 weeks": weekday_mean(4),
        "Same day last year": same_day_last_year,
        "Last year x recent growth": yearly_scaled_weekday(4),
    }
