import numpy as np
import pandas as pd
import pytest

from demandiq.backtest import backtest, to_wide
from demandiq.baselines import moving_average, naive, same_day_last_year, seasonal_naive, weekday_mean
from demandiq.data import validate_sales
from demandiq.split import TimeSplit, rolling_origins


@pytest.fixture
def history():
    idx = pd.date_range("2016-01-04", periods=400, freq="D")  # starts on a Monday
    vals = np.arange(400, dtype=float)
    return pd.DataFrame({"a": vals, "b": vals % 7})


def test_naive_repeats_last_day(history):
    fc = naive(history, 3)
    assert fc.shape == (3, 2)
    assert (fc[:, 0] == 399).all()


def test_seasonal_naive_copies_last_week(history):
    fc = seasonal_naive(7)(history, 10)
    assert list(fc[:7, 1]) == list(history["b"].iloc[-7:])
    assert list(fc[7:, 1]) == list(history["b"].iloc[-7:-4])


def test_weekday_mean_is_exact_on_pure_weekly_pattern(history):
    fc = weekday_mean(4)(history, 7)
    assert list(fc[:, 1]) == list(history["b"].iloc[-7:])


def test_moving_average(history):
    assert moving_average(4)(history, 2)[0, 0] == pytest.approx(np.mean([396, 397, 398, 399]))


def test_same_day_last_year_alignment(history):
    fc = same_day_last_year(history, 5)
    assert list(fc[:, 0]) == [400 - 364 + k for k in range(5)]


def test_rolling_origins_stay_inside_window():
    start, end = pd.Timestamp("2017-06-30"), pd.Timestamp("2017-09-30")
    origins = rolling_origins(start, end, horizon=30, step=7)
    assert origins[0] == start
    assert all(o + pd.Timedelta(days=30) <= end for o in origins)


def test_time_split_has_no_overlap():
    df = pd.DataFrame({"date": pd.date_range("2017-06-25", "2017-10-05"), "store": 1, "item": 1, "sales": 1.0})
    split = TimeSplit(pd.Timestamp("2017-06-30"), pd.Timestamp("2017-09-30"))
    tr, va, te = split.apply(df)
    assert tr["date"].max() < va["date"].min() and va["date"].max() < te["date"].min()
    assert len(tr) + len(va) + len(te) == len(df)


def test_backtest_never_uses_future():
    # Series that jumps after the origin: a model that peeks would score perfectly.
    dates = pd.date_range("2016-01-01", "2017-03-31")
    sales = np.where(dates > pd.Timestamp("2017-01-31"), 100.0, 1.0)
    df = pd.DataFrame({"date": dates, "store": 1, "item": 1, "sales": sales})
    res = backtest(to_wide(df), {"naive": naive}, [pd.Timestamp("2017-01-31")], horizon=14, report_horizons=(14,))
    assert res.loc[0, "WAPE"] == pytest.approx(0.99)


def test_validation_flags_duplicates_and_gaps():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2017-01-01", "2017-01-01", "2017-01-03"]),
        "store": [1, 1, 1], "item": [1, 1, 1], "sales": [1.0, 1.0, 2.0],
    })
    rep = validate_sales(df)
    assert rep.duplicate_rows == 1
    assert rep.series_with_gaps == 1
    assert not rep.ok
