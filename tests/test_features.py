import numpy as np
import pandas as pd
import pytest

from demandiq.features import FEATURE_COLUMNS, MIN_HISTORY, build_features, training_origins


def make_wide(values, start="2020-01-01", series=None) -> pd.DataFrame:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if series is None:
        series = [(1, i + 1) for i in range(values.shape[1])]
    idx = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame(values, index=idx, columns=pd.MultiIndex.from_tuples(series, names=["store", "item"]))


@pytest.fixture
def random_wide():
    rng = np.random.default_rng(0)
    series = [(s, i) for s in (1, 2) for i in (1, 2, 3)]
    return make_wide(rng.poisson(50, size=(700, len(series))), series=series)


# 1. The most important test: features must not change when the future changes.
@pytest.mark.parametrize("origin_pos", [MIN_HISTORY - 1, 600])
def test_no_leakage_future_sales_do_not_change_features(random_wide, origin_pos):
    origin = random_wide.index[origin_pos]
    before = build_features(random_wide, [origin])

    tampered = random_wide.copy()
    tampered.loc[tampered.index > origin] = 9999.0
    after = build_features(tampered, [origin])

    assert (after["target"] == 9999).all()  # the tampering really reached every target
    assert not (before["target"] == 9999).any()
    pd.testing.assert_frame_equal(before.drop(columns="target"), after.drop(columns="target"))


# 2. Shape and keys.
def test_row_count_and_keys(random_wide):
    origins = random_wide.index[[MIN_HISTORY - 1, 500, 600]]
    df = build_features(random_wide, origins, horizon=30)

    assert len(df) == len(origins) * random_wide.shape[1] * 30
    assert not df.duplicated(["origin", "store", "item", "h"]).any()
    assert ((df["date"] - df["origin"]).dt.days == df["h"]).all()
    assert isinstance(df["store"].dtype, pd.CategoricalDtype)
    assert isinstance(df["item"].dtype, pd.CategoricalDtype)
    assert set(FEATURE_COLUMNS) <= set(df.columns)


# 3. Values against hand calculations.
def test_hand_computed_values():
    n = 500
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    # item 1: sales on day t equal t (0, 1, 2, ...), so every window mean is easy to work out.
    # item 2: sales = 10 * weekday (Mon=0 ... Sun=60), a pure weekly pattern.
    wide = make_wide(np.column_stack([np.arange(n), 10 * idx.day_of_week]))
    origin = idx[460]
    df = build_features(wide, [origin])

    s1 = df[df["item"] == 1].set_index("h")
    approx = lambda x: pytest.approx(x, rel=1e-6)  # noqa: E731  (features are float32)

    # Recent level: days 454..460 -> 457; 433..460 -> 446.5; 370..460 -> 415.
    assert s1.loc[1, "mean_7"] == approx(457.0)
    assert s1.loc[1, "mean_28"] == approx(446.5)
    assert s1.loc[1, "mean_91"] == approx(415.0)

    # Same weekday as d = 460 + h, in the 4 weeks ending at 460:
    #   h=1  -> d=461 -> days 454, 447, 440, 433 -> 443.5
    #   h=7  -> d=467 -> days 460, 453, 446, 439 -> 449.5
    #   h=10 -> d=470 -> days 456, 449, 442, 435 -> 445.5
    assert s1.loc[1, "weekday_mean_4w"] == approx(443.5)
    assert s1.loc[7, "weekday_mean_4w"] == approx(449.5)
    assert s1.loc[10, "weekday_mean_4w"] == approx(445.5)

    # Last year: ly_sales = sales on d - 364.  h=1 -> day 97; h=30 -> day 126.
    assert s1.loc[1, "ly_sales"] == approx(97.0)
    assert s1.loc[30, "ly_sales"] == approx(126.0)
    # ly_mean_7 at h=1: days 94..100 -> 97.
    assert s1.loc[1, "ly_mean_7"] == approx(97.0)

    # yoy_growth: sum(433..460) / sum(69..96) = 14*893 / 14*165 = 12502 / 2310
    assert s1.loc[1, "yoy_growth"] == approx(12502 / 2310)
    # ly_seasonal_ratio at h=1: 97 / mean(69..96) = 97 / 82.5; level_x_shape = 446.5 * that.
    assert s1.loc[1, "ly_seasonal_ratio"] == approx(97 / 82.5)
    assert s1.loc[1, "level_x_shape"] == approx(446.5 * 97 / 82.5)
    assert s1.loc[1, "target"] == approx(461.0)

    # Pure weekly pattern: the same-weekday mean and last year's value (364 = 52 weeks back)
    # must both equal 10 * weekday of the target date, for every horizon.
    s2 = df[df["item"] == 2]
    expected = 10.0 * s2["date"].dt.day_of_week
    assert np.allclose(s2["weekday_mean_4w"], expected)
    assert np.allclose(s2["ly_sales"], expected)
    assert np.allclose(s2["mean_7"], 30.0)  # mean of 0, 10, ..., 60
    assert (s2["day_of_week"] == s2["date"].dt.day_of_week).all()
    assert (s2["is_weekend"] == (s2["date"].dt.day_of_week >= 5)).all()


# 4. Training origins never produce targets after `last`.
@pytest.mark.parametrize("last", pd.date_range("2021-03-01", periods=10, freq="D"))
def test_training_origins_never_pass_last(last):
    wide = make_wide(np.zeros(800))
    first = pd.Timestamp("2021-01-04")
    origins = training_origins(wide, first, last)

    assert origins[0] == first
    assert all(o + pd.Timedelta(days=30) <= last for o in origins)
    assert origins[-1] + pd.Timedelta(days=7 + 30) > last  # and no valid origin was dropped
    assert all((b - a).days == 7 for a, b in zip(origins, origins[1:]))


def test_error_when_origin_lacks_history(random_wide):
    with pytest.raises(ValueError, match="history"):
        build_features(random_wide, [random_wide.index[MIN_HISTORY - 2]])


def test_without_target_allows_origin_at_last_date(random_wide):
    df = build_features(random_wide, [random_wide.index[-1]], with_target=False)
    assert "target" not in df.columns
    assert len(df) == random_wide.shape[1] * 30
    with pytest.raises(ValueError, match="past the last date"):
        build_features(random_wide, [random_wide.index[-1]], with_target=True)
