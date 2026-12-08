"""Serve forecasts from the trained LightGBM model, one store-item series at a time.

This is the read-only layer used by the API (api/main.py) and the dashboard. It loads the
sales file and the model lazily, once, and caches them; ``configure()`` points the module at
another file (the tests use synthetic data) and clears the caches.

Model
-----
By default the model is ``models/<chosen>.txt``, with the target mode recorded in
``models/final_choice.json`` (written by scripts/choose_final.py). For another model file,
the target mode is read from its model card (``<same stem>.json``) when one exists.

Leakage rule
------------
A forecast from origin ``o`` uses only sales on dates <= o. This is enforced structurally:
the sales matrix is cut at ``o`` *before* any feature is built, so later sales are not even
visible to ``build_features``. Forecasting from an origin inside the data therefore gives
exactly what the model would have said on that day, whatever happened afterwards.
"""
from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from .backtest import to_wide
from .data import DEFAULT_PATH, load_sales
from .features import MIN_HISTORY, build_features
from .lgbm_model import TARGET_MODES, predict_lgbm

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
FINAL_CHOICE = MODELS_DIR / "final_choice.json"
FALLBACK_MODEL = "lgbm_raw"
FALLBACK_MODE = "raw"
MAX_FORECAST_HORIZON = 30  # the model was trained on h = 1..30

DateLike = str | dt.date | pd.Timestamp


class UnknownSeriesError(ValueError):
    """The (store, item) pair is not in the data."""


_lock = threading.Lock()
_data_path: Path = DEFAULT_PATH
_model_path: Path | None = None  # None = models/<chosen>.txt
_wide: pd.DataFrame | None = None
_booster: lgb.Booster | None = None


# --- configuration -------------------------------------------------------------------------

def configure(data_path: str | Path | None = None, model_path: str | Path | None = None) -> None:
    """Use another sales CSV and/or model file (None = the default) and clear all caches."""
    global _data_path, _model_path, _wide, _booster
    with _lock:
        _data_path = Path(data_path) if data_path is not None else DEFAULT_PATH
        _model_path = Path(model_path) if model_path is not None else None
        _wide = None
        _booster = None


def final_choice() -> dict:
    """models/final_choice.json as a dict ({} if it does not exist yet)."""
    if FINAL_CHOICE.exists():
        return json.loads(FINAL_CHOICE.read_text(encoding="utf-8"))
    return {}


def model_info() -> dict:
    """Name, path, target mode and whether the file exists. Cheap: does not load the model."""
    choice = final_choice()
    if _model_path is None:
        name = choice.get("chosen", FALLBACK_MODEL)
        path = MODELS_DIR / f"{name}.txt"
        mode = choice.get("target_mode", FALLBACK_MODE)
    else:
        path = _model_path
        name = path.stem
        card = path.with_suffix(".json")
        if card.exists():
            mode = json.loads(card.read_text(encoding="utf-8")).get("target_mode", FALLBACK_MODE)
        else:
            mode = choice.get("target_mode", FALLBACK_MODE)
    if mode not in TARGET_MODES:
        raise ValueError(f"Unknown target mode {mode!r} for model {path}")
    return {"name": name, "path": str(path), "target_mode": mode, "exists": path.exists()}


def data_path() -> Path:
    """The sales CSV currently in use."""
    return _data_path


# --- lazy, cached loading ------------------------------------------------------------------

def _get_wide() -> pd.DataFrame:
    global _wide
    with _lock:
        if _wide is None:
            if not _data_path.exists():
                raise FileNotFoundError(
                    f"Sales data not found at {_data_path}. Download train.csv from the Kaggle "
                    "'Store Item Demand Forecasting Challenge' into data/raw/."
                )
            _wide = to_wide(load_sales(_data_path))
        return _wide


def _get_booster() -> tuple[lgb.Booster, str]:
    global _booster
    info = model_info()
    with _lock:
        if _booster is None:
            if not info["exists"]:
                raise FileNotFoundError(
                    f"Model file not found at {info['path']}. Train it with "
                    "'python scripts/train_lgbm.py' (then 'python scripts/choose_final.py')."
                )
            _booster = lgb.Booster(model_file=info["path"])
        return _booster, info["target_mode"]


# --- helpers --------------------------------------------------------------------------------

def _check_series(wide: pd.DataFrame, store: int, item: int) -> tuple[int, int]:
    key = (int(store), int(item))
    if key not in wide.columns:
        raise UnknownSeriesError(f"No series for store {key[0]}, item {key[1]} in the data")
    return key


def _to_date(wide: pd.DataFrame, value: DateLike | None, name: str) -> pd.Timestamp:
    if value is None:
        return wide.index[-1]
    ts = pd.Timestamp(value).normalize()
    if ts not in wide.index:
        raise ValueError(
            f"{name} {ts.date()} is not a date in the data "
            f"({wide.index[0].date()} .. {wide.index[-1].date()})"
        )
    return ts


# --- public API -----------------------------------------------------------------------------

def data_end() -> pd.Timestamp:
    """Last date in the data."""
    return _get_wide().index[-1]


def series() -> list[tuple[int, int]]:
    """Available (store, item) pairs, sorted."""
    return sorted((int(s), int(i)) for s, i in _get_wide().columns)


def actuals(store: int, item: int, end: DateLike | None = None, days: int = 90) -> list[dict]:
    """Observed sales for the `days` days ending at `end` (default: data_end()), oldest first."""
    wide = _get_wide()
    key = _check_series(wide, store, item)
    end_ts = _to_date(wide, end, "end")
    if days < 1:
        raise ValueError(f"days must be >= 1, got {days}")
    values = wide.loc[:end_ts, key].iloc[-days:]
    return [{"date": d.strftime("%Y-%m-%d"), "sales": float(v)} for d, v in values.items()]


def forecast(
    store: int, item: int, origin: DateLike | None = None, horizon: int = MAX_FORECAST_HORIZON
) -> list[dict]:
    """Forecast origin+1 .. origin+horizon for one series, using only sales on dates <= origin.

    `origin` defaults to data_end(). Forecasts are in units and never negative.
    """
    if not 1 <= horizon <= MAX_FORECAST_HORIZON:
        raise ValueError(f"horizon must be between 1 and {MAX_FORECAST_HORIZON}, got {horizon}")
    wide = _get_wide()
    key = _check_series(wide, store, item)
    origin_ts = _to_date(wide, origin, "origin")
    n_history = wide.index.get_loc(origin_ts) + 1
    if n_history < MIN_HISTORY:
        raise ValueError(
            f"origin {origin_ts.date()} has {n_history} days of history; at least {MIN_HISTORY} "
            f"are needed (earliest valid origin: "
            f"{wide.index[MIN_HISTORY - 1].date() if len(wide) >= MIN_HISTORY else 'none'})"
        )
    booster, target_mode = _get_booster()

    # The leakage rule: cut the data at the origin before any feature is built.
    history = wide.loc[:origin_ts]
    # Build for all series so store/item categories match training, then keep one series.
    feats = build_features(history, [origin_ts], horizon=horizon, with_target=False)
    rows = feats[(feats["store"] == key[0]) & (feats["item"] == key[1])].sort_values("h")
    pred = predict_lgbm(booster, rows, target_mode)
    return [
        {"date": pd.Timestamp(d).strftime("%Y-%m-%d"), "forecast": float(p)}
        for d, p in zip(rows["date"], pred)
    ]
