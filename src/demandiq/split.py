"""Time-based splits. Never shuffle time series: the model must only see the past.

Layout for the 2013-2017 data:
    train       : everything up to 2017-06-30
    validation  : 2017-07-01 .. 2017-09-30   (used for model selection / backtests)
    test        : 2017-10-01 .. 2017-12-31   (touched once, at the very end)
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TimeSplit:
    train_end: pd.Timestamp
    valid_end: pd.Timestamp

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train = df[df["date"] <= self.train_end]
        valid = df[(df["date"] > self.train_end) & (df["date"] <= self.valid_end)]
        test = df[df["date"] > self.valid_end]
        return train, valid, test


DEFAULT_SPLIT = TimeSplit(pd.Timestamp("2017-06-30"), pd.Timestamp("2017-09-30"))


def rolling_origins(start: pd.Timestamp, end: pd.Timestamp, horizon: int, step: int = 7) -> list[pd.Timestamp]:
    """Forecast origins (last day of known history) such that origin + horizon stays within `end`.

    Example: start=2017-06-30, end=2017-09-30, horizon=30, step=7 gives weekly origins
    from 2017-06-30 to 2017-08-25, each followed by a full 30-day window inside validation.
    """
    origins = []
    origin = start
    while origin + pd.Timedelta(days=horizon) <= end:
        origins.append(origin)
        origin += pd.Timedelta(days=step)
    return origins
