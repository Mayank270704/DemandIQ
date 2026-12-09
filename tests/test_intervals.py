"""Tests for demandiq.intervals on synthetic data with tiny models (no real data or model files: runs in CI)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demandiq import forecast as fc
from demandiq import intervals
from demandiq.backtest import to_wide
from demandiq.data import load_sales
from demandiq.features import build_features, training_origins
from demandiq.lgbm_model import fit_lgbm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_synthetic  # noqa: E402

FAST = {"learning_rate": 0.1, "num_leaves": 15, "min_data_in_leaf": 50}
ORIGIN = "2016-06-30"


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """Synthetic CSV, a tiny point model and tiny q10 / q90 models; forecast and intervals point at them."""
    folder = tmp_path_factory.mktemp("intervals")
    csv = folder / "train.csv"
    make_synthetic.main(csv, n_stores=2, n_items=3)
    wide = to_wide(load_sales(csv))
    train = build_features(wide, training_origins(wide, "2014-04-01", "2016-06-30", step_days=14))
    point, _ = fit_lgbm(train, None, "raw", FAST, num_boost_round=30)
    point.save_model(folder / "point.txt")
    (folder / "point.json").write_text(json.dumps({"target_mode": "raw"}))
    paths = {}
    for alpha in (0.1, 0.9):
        booster, _ = intervals.fit_quantile(train, None, alpha, FAST, num_boost_round=30)
        paths[alpha] = folder / f"q{int(alpha * 100)}.txt"
        booster.save_model(paths[alpha])
    fc.configure(data_path=csv, model_path=folder / "point.txt")
    intervals.configure(paths[0.1], paths[0.9])
    yield {"folder": folder, "csv": csv, "q10": paths[0.1], "q90": paths[0.9]}
    fc.configure()
    intervals.configure()


def test_keys_length_and_dates(setup):
    out = intervals.forecast_quantiles(1, 2, origin=ORIGIN, horizon=30)
    assert len(out) == 30
    assert all(set(r) == {"date", "p10", "p50", "p90"} for r in out)
    assert [r["date"] for r in out] == [d.strftime("%Y-%m-%d") for d in
                                        pd.date_range("2016-07-01", periods=30, freq="D")]
    assert all(isinstance(r[k], float) for r in out for k in ("p10", "p50", "p90"))
    # default origin = last date in the data
    default = intervals.forecast_quantiles(1, 2, horizon=7)
    assert default[0]["date"] == (fc.data_end() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    assert len(default) == 7


def test_ordered_non_negative_and_p50_is_the_point_forecast(setup):
    out = intervals.forecast_quantiles(2, 3, origin=ORIGIN)
    for r in out:
        assert 0 <= r["p10"] <= r["p50"] <= r["p90"]
    assert sum(r["p90"] - r["p10"] for r in out) > 0
    point = fc.forecast(2, 3, origin=ORIGIN)
    # p50 is the served point forecast unless sorting moved it (a crossing)
    for r, p in zip(out, point):
        if r["p10"] <= p["forecast"] <= r["p90"]:
            assert r["p50"] == pytest.approx(p["forecast"], rel=1e-12)


@pytest.mark.parametrize("quantiles", [(0.1, 0.9), (0.05, 0.5, 0.95), (0.5,)])
def test_unsupported_quantiles(setup, quantiles):
    with pytest.raises(ValueError, match="quantiles"):
        intervals.forecast_quantiles(1, 1, origin=ORIGIN, quantiles=quantiles)


def test_bad_inputs_raise_like_forecast(setup):
    with pytest.raises(ValueError, match="horizon"):
        intervals.forecast_quantiles(1, 1, origin=ORIGIN, horizon=31)
    with pytest.raises(fc.UnknownSeriesError):
        intervals.forecast_quantiles(9, 1, origin=ORIGIN)
    with pytest.raises(ValueError, match="history"):
        intervals.forecast_quantiles(1, 1, origin="2013-06-30")


class _Stub:
    """Stands in for a Booster: predict() returns a fixed array."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)
        self.best_iteration = 0

    def predict(self, x, num_iteration=None):
        assert len(x) == len(self.values)
        return self.values


def test_sorting_fixes_crossing_and_clips(setup):
    wide = fc._get_wide()
    feats = build_features(wide.loc[:ORIGIN], [pd.Timestamp(ORIGIN)], horizon=1, with_target=False)
    assert len(feats) == 6
    q10 = [5.0, 9.0, 1.0, -2.0, 3.0, 4.0]
    p50 = [6.0, 2.0, 1.5, -1.0, 7.0, 4.0]  # point model output in units (raw mode clips at 0)
    q90 = [7.0, 3.0, 0.5, -3.0, 2.0, 4.0]
    out = intervals.predict_quantile_frame(feats, _Stub(p50), _Stub(q10), _Stub(q90), "raw")
    expected = np.clip(np.sort(np.column_stack([q10, np.clip(p50, 0, None), q90]), axis=1), 0, None)
    np.testing.assert_allclose(out, expected)
    assert out.shape == (6, 3)
    assert (np.diff(out, axis=1) >= 0).all() and (out >= 0).all()
    np.testing.assert_allclose(out[1], [2.0, 3.0, 9.0])  # q10 > q90 and p50 below both


def test_no_leakage_from_sales_after_origin(setup, tmp_path):
    before = intervals.forecast_quantiles(2, 1, origin=ORIGIN)
    df = pd.read_csv(setup["csv"])
    df.loc[pd.to_datetime(df["date"]) > pd.Timestamp(ORIGIN), "sales"] = 9999
    tampered = tmp_path / "tampered.csv"
    df.to_csv(tampered, index=False)
    point = fc.model_info()["path"]
    fc.configure(data_path=tampered, model_path=point)
    try:
        assert fc.actuals(2, 1, end="2016-07-05", days=1)[0]["sales"] == 9999  # the tampering took effect
        after = intervals.forecast_quantiles(2, 1, origin=ORIGIN)
    finally:
        fc.configure(data_path=setup["csv"], model_path=point)
    assert after == before


def test_missing_model_file(setup):
    intervals.configure(setup["folder"] / "nope.txt", setup["q90"])
    try:
        with pytest.raises(FileNotFoundError, match="train_quantiles.py"):
            intervals.forecast_quantiles(1, 1, origin=ORIGIN)
    finally:
        intervals.configure(setup["q10"], setup["q90"])
    assert len(intervals.forecast_quantiles(1, 1, origin=ORIGIN, horizon=3)) == 3


def test_default_paths_are_the_serving_models(setup):
    intervals.configure()
    try:
        assert intervals.model_path(0.1).name == "lgbm_q10_serve.txt"
        assert intervals.model_path(0.9).name == "lgbm_q90_serve.txt"
    finally:
        intervals.configure(setup["q10"], setup["q90"])
