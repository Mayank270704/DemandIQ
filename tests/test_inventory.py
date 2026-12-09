"""Tests for demandiq.inventory. They need neither the real data nor model files (they run in CI)."""
import math
from statistics import NormalDist

import numpy as np
import pytest

from demandiq import intervals, inventory
from demandiq.inventory import (
    Z_DENOMINATOR,
    order_up_to_level,
    policy_from_quantiles,
    recommend,
    simulate_order_up_to,
    summarize_simulation,
)

POLICY_KEYS = {"lead_time_days", "service_level", "z", "on_hand", "lead_time_demand", "sigma_daily",
               "safety_stock", "reorder_point", "order_quantity"}


# --- policy_from_quantiles ------------------------------------------------------------------

def test_policy_hand_computed():
    p50 = np.array([10.0, 12.0, 14.0, 16.0])
    p10 = p50 - np.array([2.563, 5.126, 2.563, 5.126]) / 2   # widths 2.563, 5.126, ...
    p90 = p50 + np.array([2.563, 5.126, 2.563, 5.126]) / 2
    out = policy_from_quantiles(p10, p50, p90, service_level=0.95, on_hand=20)
    z = NormalDist().inv_cdf(0.95)
    assert set(out) == POLICY_KEYS
    assert out["lead_time_days"] == 4 and isinstance(out["lead_time_days"], int)
    assert out["lead_time_demand"] == pytest.approx(52.0)
    assert out["sigma_daily"] == pytest.approx(1.5)            # mean of 1 and 2
    assert out["z"] == pytest.approx(z)
    assert out["safety_stock"] == pytest.approx(z * 1.5 * 2.0)  # sqrt(4) = 2
    assert out["reorder_point"] == pytest.approx(52.0 + z * 3.0)
    assert out["order_quantity"] == pytest.approx(52.0 + z * 3.0 - 20)
    assert out["on_hand"] == 20.0 and out["service_level"] == 0.95
    assert all(isinstance(v, (int, float)) for v in out.values())


def test_policy_order_quantity_clipped_at_zero():
    p = np.full(7, 5.0)
    out = policy_from_quantiles(p - 1, p, p + 1, service_level=0.9, on_hand=1000)
    assert out["order_quantity"] == 0.0
    assert out["reorder_point"] < 1000


def test_policy_median_service_level_has_no_safety_stock():
    p = np.array([3.0, 4.0, 5.0])
    out = policy_from_quantiles(p - 2, p, p + 2, service_level=0.5)
    assert out["z"] == pytest.approx(0.0, abs=1e-12)
    assert out["reorder_point"] == pytest.approx(12.0)


def test_policy_rejects_mismatched_or_empty_arrays():
    with pytest.raises(ValueError):
        policy_from_quantiles(np.ones(3), np.ones(4), np.ones(3))
    with pytest.raises(ValueError):
        policy_from_quantiles(np.array([]), np.array([]), np.array([]))


def test_order_up_to_level_matches_policy():
    rng = np.random.default_rng(0)
    p50 = rng.uniform(5, 20, size=(3, 14))
    p10, p90 = p50 - 3, p50 + rng.uniform(1, 6, size=(3, 14))
    sigma = ((p90 - p10) / Z_DENOMINATOR).mean(axis=1)
    levels = order_up_to_level(p50, sigma, 0.98)
    for i in range(3):
        assert levels[i] == pytest.approx(policy_from_quantiles(p10[i], p50[i], p90[i], 0.98)["reorder_point"])


# --- recommend --------------------------------------------------------------------------------

def canned(store, item, origin=None, horizon=30, quantiles=(0.1, 0.5, 0.9)):
    return [{"date": f"2018-01-{d:02d}", "p10": 8.0, "p50": 10.0, "p90": 10.0 + 2.563 * 2 - 2.0}
            for d in range(1, horizon + 1)]


@pytest.fixture
def canned_quantiles(monkeypatch):
    calls = []

    def fake(store, item, origin=None, horizon=30, quantiles=(0.1, 0.5, 0.9)):
        calls.append({"store": store, "item": item, "origin": origin, "horizon": horizon})
        return canned(store, item, origin, horizon)

    monkeypatch.setattr(intervals, "forecast_quantiles", fake)
    return calls


def test_recommend_uses_forecast_quantiles(canned_quantiles):
    out = recommend(3, 7, lead_time_days=9, service_level=0.9, on_hand=40, origin="2017-12-31")
    assert canned_quantiles == [{"store": 3, "item": 7, "origin": "2017-12-31", "horizon": 9}]
    assert set(out) == POLICY_KEYS | {"store", "item", "origin", "forecast"}
    assert out["store"] == 3 and out["item"] == 7 and out["origin"] == "2017-12-31"
    assert len(out["forecast"]) == 9 and set(out["forecast"][0]) == {"date", "p10", "p50", "p90"}
    # p90 - p10 = 2 * 2.563, so sigma_daily = 2
    z = NormalDist().inv_cdf(0.9)
    assert out["sigma_daily"] == pytest.approx(2.0)
    assert out["reorder_point"] == pytest.approx(90.0 + z * 2.0 * 3.0)
    assert out["order_quantity"] == pytest.approx(90.0 + z * 6.0 - 40)


def test_recommend_origin_defaults_from_forecast(canned_quantiles):
    out = recommend(1, 1)
    assert canned_quantiles[0]["origin"] is None and canned_quantiles[0]["horizon"] == 7
    assert out["origin"] == "2017-12-31"
    assert out["lead_time_days"] == 7 and out["service_level"] == 0.95


@pytest.mark.parametrize("kwargs", [
    {"lead_time_days": 0}, {"lead_time_days": 31}, {"lead_time_days": 2.5},
    {"service_level": 0.49}, {"service_level": 0.9995}, {"service_level": 1.0}, {"service_level": float("nan")},
    {"on_hand": -1}, {"on_hand": float("nan")},
])
def test_recommend_validation(canned_quantiles, kwargs):
    with pytest.raises(ValueError):
        recommend(1, 1, **kwargs)
    assert canned_quantiles == []  # rejected before any forecast is made


def test_recommend_accepts_boundaries(canned_quantiles):
    recommend(1, 1, lead_time_days=1, service_level=0.5, on_hand=0)
    recommend(1, 1, lead_time_days=30, service_level=0.999, on_hand=0)


def test_recommend_passes_errors_through(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("no model")

    monkeypatch.setattr(intervals, "forecast_quantiles", missing)
    with pytest.raises(FileNotFoundError):
        recommend(1, 1)


# --- simulation core --------------------------------------------------------------------------

def test_perfect_forecast_gives_full_fill_and_expected_path():
    # Constant demand 10/day, 2 series, reviews at the end of days -1, 6, 13 (weekly), lead time 7,
    # protection 14 days, zero spread: S = 140. Initial stock 70 (one week of cover).
    demand = np.full((21, 2), 10.0)
    reviews = [-1, 6, 13]
    S = np.full((3, 2), 140.0)
    res = simulate_order_up_to(demand, np.full(2, 70.0), reviews, S, lead_time=7)
    summ = summarize_simulation(res)
    assert summ["fill_rate"] == 1.0 and summ["stockout_days"] == 0
    # First order: 140 - 70 = 70, arrives start of day 6 when 10 are left.
    # Later orders: on-hand at the end of day 6 is 10 + 70 - 10 = 70, so order 70 again.
    np.testing.assert_allclose(res["orders"], 70.0)
    np.testing.assert_array_equal(res["arrival_day"], [6, 13, 20])
    expected = np.array([60, 50, 40, 30, 20, 10, 70, 60, 50, 40, 30, 20, 10, 70, 60, 50, 40, 30, 20, 10, 70.0])
    np.testing.assert_allclose(res["end_on_hand"][:, 0], expected)
    np.testing.assert_allclose(res["leftover"], 10.0)  # 10 units left the day before each delivery
    assert summ["avg_inventory"] == pytest.approx(expected.mean())
    assert summ["avg_inventory_days"] == pytest.approx(expected.mean() / 10)
    assert summ["units_ordered"] == 3 * 70 * 2


def test_lost_sales_and_stockouts():
    # One series, no reorder (S = 0): 5 units of stock against demand 2/day.
    demand = np.full((4, 1), 2.0)
    res = simulate_order_up_to(demand, np.array([5.0]), [-1], np.zeros((1, 1)), lead_time=2)
    np.testing.assert_allclose(res["sold"][:, 0], [2, 2, 1, 0])
    np.testing.assert_allclose(res["lost"][:, 0], [0, 0, 1, 2])
    np.testing.assert_array_equal(res["stockout"][:, 0], [False, False, True, True])
    s = summarize_simulation(res)
    assert s["fill_rate"] == pytest.approx(5 / 8)
    assert s["stockout_days"] == 2 and s["stockout_pct"] == pytest.approx(0.5)
    assert s["units_lost"] == pytest.approx(3) and s["units_ordered"] == 0
    np.testing.assert_allclose(res["leftover"], [[3.0]])  # end of day 0, before the (empty) arrival on day 1


def test_order_quantity_uses_on_hand_at_review_and_is_clipped():
    # Day 0 demand 0 then high: overstocked series orders nothing, the other orders S - on_hand.
    demand = np.array([[0.0, 0.0], [5.0, 5.0], [5.0, 5.0]])
    res = simulate_order_up_to(demand, np.array([100.0, 3.0]), [0], np.array([[20.0, 20.0]]), lead_time=1)
    np.testing.assert_allclose(res["orders"], [[0.0, 17.0]])
    np.testing.assert_allclose(res["sold"][:, 1], [0, 5, 5])        # 3 + 17 available from day 1
    np.testing.assert_allclose(res["end_on_hand"][:, 0], [100, 95, 90])


def test_outstanding_orders_count_in_inventory_position():
    # Lead time longer than the review period: the second review sees the first order in transit.
    demand = np.zeros((6, 1))
    res = simulate_order_up_to(demand, np.array([0.0]), [-1, 0], np.array([[10.0], [10.0]]), lead_time=3)
    np.testing.assert_allclose(res["orders"], [[10.0], [0.0]])
    np.testing.assert_allclose(res["end_on_hand"][:, 0], [0, 0, 10, 10, 10, 10])


def test_arrival_after_horizon_is_counted_as_ordered_but_never_received():
    demand = np.ones((3, 1))
    res = simulate_order_up_to(demand, np.array([3.0]), [2], np.array([[5.0]]), lead_time=7)
    assert res["orders"][0, 0] == 5.0 and np.isnan(res["leftover"][0, 0])
    assert np.isnan(summarize_simulation(res)["leftover_per_series_week"])


@pytest.mark.parametrize("bad", [
    dict(demand=-np.ones((3, 1))),
    dict(initial_on_hand=np.array([1.0, 2.0])),
    dict(review_days=[1, 0]),
    dict(review_days=[-2]),
    dict(order_up_to=np.ones((2, 1))),
    dict(lead_time=0),
])
def test_simulation_validation(bad):
    args = dict(demand=np.ones((3, 1)), initial_on_hand=np.array([1.0]), review_days=[0],
                order_up_to=np.ones((1, 1)), lead_time=1)
    args.update(bad)
    with pytest.raises(ValueError):
        simulate_order_up_to(**args)


def test_higher_service_level_holds_more_stock():
    rng = np.random.default_rng(1)
    demand = rng.poisson(20, size=(56, 50)).astype(float)
    reviews = np.arange(-1, 49, 7)
    mean = np.full((len(reviews), 50, 14), 20.0)
    out = {}
    for sl in (0.8, 0.99):
        S = order_up_to_level(mean, math.sqrt(20), sl)
        out[sl] = summarize_simulation(simulate_order_up_to(demand, np.full(50, 140.0), reviews, S, 7))
    assert out[0.99]["avg_inventory"] > out[0.8]["avg_inventory"]
    assert out[0.99]["fill_rate"] >= out[0.8]["fill_rate"]
    assert inventory.summarize_simulation is summarize_simulation
