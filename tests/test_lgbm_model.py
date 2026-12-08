import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demandiq.backtest import to_wide
from demandiq.data import load_sales
from demandiq.features import build_features, training_origins
from demandiq.lgbm_model import FEATURES, fit_lgbm, predict_lgbm, predict_raw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_synthetic  # noqa: E402

FAST = {"learning_rate": 0.1, "num_leaves": 15, "min_data_in_leaf": 50}


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    path = tmp_path_factory.mktemp("synthetic") / "train.csv"
    make_synthetic.main(path, n_stores=2, n_items=3)
    wide = to_wide(load_sales(path))
    fit = build_features(wide, training_origins(wide, "2014-04-01", "2015-06-30"))
    valid = build_features(wide, training_origins(wide, "2015-07-01", "2015-09-30"))
    return fit, valid


@pytest.mark.parametrize("mode", ["raw", "ratio"])
def test_fit_and_predict_both_modes(frames, mode):
    fit, valid = frames
    booster, best_iteration = fit_lgbm(fit, valid, mode, FAST, num_boost_round=200)
    assert 1 <= best_iteration <= 200
    assert booster.feature_name() == FEATURES

    pred = predict_lgbm(booster, valid, mode)
    assert pred.shape == (len(valid),)
    assert not np.isnan(pred).any()
    assert (pred >= 0).all()


@pytest.mark.parametrize("mode", ["raw", "ratio"])
def test_refit_without_early_stopping_uses_exact_rounds(frames, mode):
    fit, _ = frames
    booster, best_iteration = fit_lgbm(fit, None, mode, FAST, num_boost_round=30)
    assert best_iteration == 30
    assert booster.current_iteration() == 30


def test_ratio_mode_multiplies_back_by_mean_28(frames):
    fit, valid = frames
    booster, _ = fit_lgbm(fit, valid, "ratio", FAST, num_boost_round=100)
    pred = predict_lgbm(booster, valid, "ratio")
    raw = predict_raw(booster, valid)
    np.testing.assert_allclose(pred / valid["mean_28"].to_numpy(), np.clip(raw, 0, None), rtol=1e-12)
    # the booster's raw output is a ratio around 1, not units
    assert 0.5 < np.median(raw) < 2.0


def test_unknown_mode_is_rejected(frames):
    fit, valid = frames
    with pytest.raises(ValueError, match="target_mode"):
        fit_lgbm(fit, valid, "log", FAST)
    with pytest.raises(ValueError, match="target_mode"):
        predict_lgbm(None, valid, "log")
