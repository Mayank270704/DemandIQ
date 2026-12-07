"""Rolling-origin backtesting.

From each origin we forecast the next `horizon` days using only data up to the origin,
then score against what actually happened. Scores are pooled across origins and
reported for cumulative horizons (days 1-7, 1-14, 1-30).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baselines import Forecaster
from .metrics import score


def to_wide(df: pd.DataFrame) -> pd.DataFrame:
    """Long (date, store, item, sales) -> wide (date x 'store_item')."""
    wide = df.pivot_table(index="date", columns=["store", "item"], values="sales", aggfunc="sum")
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    return wide.reindex(full).fillna(0.0)


def backtest(
    wide: pd.DataFrame,
    models: dict[str, Forecaster],
    origins: list[pd.Timestamp],
    horizon: int = 30,
    report_horizons: tuple[int, ...] = (7, 14, 30),
) -> pd.DataFrame:
    rows = []
    for name, model in models.items():
        actual_parts = {h: [] for h in report_horizons}
        pred_parts = {h: [] for h in report_horizons}
        for origin in origins:
            history = wide.loc[:origin]
            future = wide.loc[origin + pd.Timedelta(days=1): origin + pd.Timedelta(days=horizon)]
            if len(future) < horizon:
                raise ValueError(f"Origin {origin.date()} lacks {horizon} future days")
            pred = model(history, horizon)
            for h in report_horizons:
                actual_parts[h].append(future.to_numpy()[:h].ravel())
                pred_parts[h].append(pred[:h].ravel())
        for h in report_horizons:
            s = score(np.concatenate(actual_parts[h]), np.concatenate(pred_parts[h]))
            rows.append({"model": name, "horizon_days": h, **s})
    return pd.DataFrame(rows)
