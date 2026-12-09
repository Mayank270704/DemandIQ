"""Inventory recommendations from the prediction intervals.

Contract (agreed before implementation; api/main.py and app/dashboard.py rely on it)
------------------------------------------------------------------------------------
policy_from_quantiles(p10, p50, p90, service_level=0.95, on_hand=0.0) -> dict
    Pure arithmetic on arrays covering the protection period (one value per day, L = len(p50)):
        lead_time_demand = sum(p50)
        sigma_daily      = mean((p90 - p10) / 2.563)   # an 80% normal interval spans 2 x 1.2816 sigma
        z                = NormalDist().inv_cdf(service_level)
        safety_stock     = z * sigma_daily * sqrt(L)
        reorder_point    = lead_time_demand + safety_stock
        order_quantity   = max(0, reorder_point - on_hand)
    Returns {"lead_time_days", "service_level", "z", "on_hand", "lead_time_demand", "sigma_daily",
    "safety_stock", "reorder_point", "order_quantity"} as plain floats/ints, full precision.

recommend(store, item, lead_time_days=7, service_level=0.95, on_hand=0, origin=None) -> dict
    intervals.forecast_quantiles(store, item, origin, horizon=lead_time_days), then
    policy_from_quantiles. Returns the policy keys plus {"store", "item", "origin": "YYYY-MM-DD",
    "forecast": [{"date", "p10", "p50", "p90"}, ...]}.
    Validation (ValueError): lead_time_days 1..30, service_level 0.5..0.999, on_hand >= 0.
    Errors from forecast_quantiles (UnknownSeriesError, FileNotFoundError, ...) pass through.

Simulation core (used by scripts/simulate_inventory.py)
-------------------------------------------------------
order_up_to_level(mean_forecast, sigma_daily, service_level)
    The same safety-stock arithmetic, vectorised: one level per row of a (..., L) forecast.
simulate_order_up_to(demand, initial_on_hand, review_days, order_up_to, lead_time)
    A periodic-review, order-up-to, lost-sales inventory simulation for many series at once.
    Pure numpy, deterministic; the only loop runs over days, every step is vectorised over series.
summarize_simulation(result)
    Pooled business metrics: fill rate, stockout days, average inventory, leftover stock, units ordered.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import intervals

Z_DENOMINATOR = 2.563  # width of an 80% normal interval in standard deviations (2 x 1.2816)

MAX_LEAD_TIME_DAYS = 30            # the quantile models forecast at most 30 days ahead
SERVICE_LEVEL_RANGE = (0.5, 0.999)


# --- policy arithmetic ------------------------------------------------------------------------

def z_score(service_level: float) -> float:
    """Standard normal quantile for a target service level (0 < service_level < 1)."""
    if not 0.0 < float(service_level) < 1.0:
        raise ValueError(f"service_level must be strictly between 0 and 1, got {service_level}")
    return NormalDist().inv_cdf(float(service_level))


def sigma_from_interval(p10: np.ndarray, p90: np.ndarray) -> np.ndarray:
    """Daily standard deviation implied by an 80% interval, averaged over the last axis."""
    p10, p90 = np.asarray(p10, dtype=np.float64), np.asarray(p90, dtype=np.float64)
    return ((p90 - p10) / Z_DENOMINATOR).mean(axis=-1)


def order_up_to_level(mean_forecast: np.ndarray, sigma_daily: np.ndarray | float,
                      service_level: float) -> np.ndarray:
    """sum(mean_forecast) + z * sigma_daily * sqrt(L), over the last axis (L = its length).

    mean_forecast: (..., L) daily expected demand over the protection period.
    sigma_daily:   broadcastable to mean_forecast.shape[:-1].
    """
    mean_forecast = np.asarray(mean_forecast, dtype=np.float64)
    if mean_forecast.ndim == 0 or mean_forecast.shape[-1] == 0:
        raise ValueError("mean_forecast must have at least one day on its last axis")
    n_days = mean_forecast.shape[-1]
    safety = z_score(service_level) * np.asarray(sigma_daily, dtype=np.float64) * math.sqrt(n_days)
    return mean_forecast.sum(axis=-1) + safety


def policy_from_quantiles(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray,
                          service_level: float = 0.95, on_hand: float = 0.0) -> dict:
    """Safety stock, reorder point and order quantity for one series (see the module docstring)."""
    p10, p50, p90 = (np.asarray(a, dtype=np.float64).ravel() for a in (p10, p50, p90))
    if not len(p10) == len(p50) == len(p90):
        raise ValueError(f"p10, p50 and p90 must have the same length, got {len(p10)}, {len(p50)}, {len(p90)}")
    if len(p50) == 0:
        raise ValueError("the quantile arrays are empty")
    n_days = len(p50)
    z = z_score(service_level)
    lead_time_demand = float(p50.sum())
    sigma_daily = float(sigma_from_interval(p10, p90))
    safety_stock = z * sigma_daily * math.sqrt(n_days)
    reorder_point = lead_time_demand + safety_stock
    on_hand = float(on_hand)
    return {
        "lead_time_days": int(n_days),
        "service_level": float(service_level),
        "z": float(z),
        "on_hand": on_hand,
        "lead_time_demand": lead_time_demand,
        "sigma_daily": sigma_daily,
        "safety_stock": float(safety_stock),
        "reorder_point": float(reorder_point),
        "order_quantity": float(max(0.0, reorder_point - on_hand)),
    }


def recommend(store: int, item: int, lead_time_days: int = 7, service_level: float = 0.95,
              on_hand: float = 0, origin=None) -> dict:
    """Order recommendation for one series from its p10/p50/p90 forecast over the lead time."""
    if isinstance(lead_time_days, bool) or int(lead_time_days) != lead_time_days \
            or not 1 <= int(lead_time_days) <= MAX_LEAD_TIME_DAYS:
        raise ValueError(f"lead_time_days must be an integer between 1 and {MAX_LEAD_TIME_DAYS}, "
                         f"got {lead_time_days}")
    lo, hi = SERVICE_LEVEL_RANGE
    if not (math.isfinite(float(service_level)) and lo <= float(service_level) <= hi):
        raise ValueError(f"service_level must be between {lo} and {hi}, got {service_level}")
    if not (math.isfinite(float(on_hand)) and float(on_hand) >= 0):
        raise ValueError(f"on_hand must be >= 0, got {on_hand}")
    lead_time_days = int(lead_time_days)

    forecast = intervals.forecast_quantiles(store, item, origin, horizon=lead_time_days)
    if len(forecast) != lead_time_days:
        raise RuntimeError(f"forecast_quantiles returned {len(forecast)} days, expected {lead_time_days}")
    forecast = [{"date": str(r["date"]), "p10": float(r["p10"]), "p50": float(r["p50"]),
                 "p90": float(r["p90"])} for r in forecast]
    policy = policy_from_quantiles(
        np.array([r["p10"] for r in forecast]),
        np.array([r["p50"] for r in forecast]),
        np.array([r["p90"] for r in forecast]),
        service_level=service_level,
        on_hand=on_hand,
    )
    # The forecast starts the day after the origin, so the origin needs no data access here.
    origin_ts = pd.Timestamp(forecast[0]["date"]) - pd.Timedelta(days=1)
    return {
        "store": int(store),
        "item": int(item),
        "origin": origin_ts.strftime("%Y-%m-%d"),
        **policy,
        "forecast": forecast,
    }


# --- simulation core --------------------------------------------------------------------------

def simulate_order_up_to(demand: np.ndarray, initial_on_hand: np.ndarray, review_days: Sequence[int],
                         order_up_to: np.ndarray, lead_time: int) -> dict:
    """Periodic-review, order-up-to, lost-sales simulation for many series at once.

    demand:          (T, N) units demanded per day (day positions 0..T-1), >= 0.
    initial_on_hand: (N,) stock at the end of day -1 (the day before the first simulated day).
    review_days:     R increasing day positions in -1..T-1. A review happens at the END of that day.
    order_up_to:     (R, N) target level S per review and series.
    lead_time:       an order placed at the end of day r is available from the START of day
                     r + lead_time (>= 1).

    At each review: order = max(0, S - inventory position), where the inventory position is
    on-hand plus orders placed but not yet arrived. Each day: deliveries due that day arrive,
    sold = min(demand, available), unmet demand is lost (no backorders).

    Returns a dict of arrays:
      sold, lost, end_on_hand (T, N); stockout (T, N) bool, True where demand > available;
      orders (R, N); arrival_day (R,) day positions; leftover (R, N) on-hand at the end of the day
      before each order arrives (the initial stock for an arrival on day 0; NaN when the arrival
      is after the last simulated day); demand (T, N) as float.
    """
    demand = np.asarray(demand, dtype=np.float64)
    if demand.ndim != 2:
        raise ValueError(f"demand must be 2-D (days, series), got shape {demand.shape}")
    n_days, n_series = demand.shape
    if (demand < 0).any() or not np.isfinite(demand).all():
        raise ValueError("demand must be finite and >= 0")
    on_hand = np.asarray(initial_on_hand, dtype=np.float64).copy()
    if on_hand.shape != (n_series,) or (on_hand < 0).any():
        raise ValueError(f"initial_on_hand must be >= 0 with shape ({n_series},), got {on_hand.shape}")
    review_days = np.asarray(review_days, dtype=np.int64)
    if review_days.ndim != 1 or len(review_days) == 0:
        raise ValueError("review_days must be a non-empty 1-D sequence")
    if (np.diff(review_days) <= 0).any() or review_days[0] < -1 or review_days[-1] > n_days - 1:
        raise ValueError(f"review_days must be increasing and within -1..{n_days - 1}")
    order_up_to = np.asarray(order_up_to, dtype=np.float64)
    if order_up_to.shape != (len(review_days), n_series) or not np.isfinite(order_up_to).all():
        raise ValueError(f"order_up_to must be finite with shape ({len(review_days)}, {n_series}), "
                         f"got {order_up_to.shape}")
    if int(lead_time) != lead_time or lead_time < 1:
        raise ValueError(f"lead_time must be an integer >= 1, got {lead_time}")
    lead_time = int(lead_time)

    n_reviews = len(review_days)
    arrival_day = review_days + lead_time
    review_index = {int(d): k for k, d in enumerate(review_days)}
    arrivals_by_day: dict[int, list[int]] = {}
    for k, d in enumerate(arrival_day):
        arrivals_by_day.setdefault(int(d), []).append(k)

    orders = np.zeros((n_reviews, n_series))
    leftover = np.full((n_reviews, n_series), np.nan)
    sold = np.zeros((n_days, n_series))
    end_on_hand = np.zeros((n_days, n_series))
    pipeline = np.zeros(n_series)  # ordered, not yet arrived

    def review(k: int) -> None:
        nonlocal pipeline
        orders[k] = np.maximum(0.0, order_up_to[k] - (on_hand + pipeline))
        pipeline = pipeline + orders[k]

    if -1 in review_index:
        review(review_index[-1])
    for d in range(n_days):
        for k in arrivals_by_day.get(d, ()):
            leftover[k] = on_hand  # = end-of-day on-hand of day d - 1 (or the initial stock)
            on_hand = on_hand + orders[k]
            pipeline = pipeline - orders[k]
        sold[d] = np.minimum(demand[d], on_hand)
        on_hand = on_hand - sold[d]
        end_on_hand[d] = on_hand
        if d in review_index:
            review(review_index[d])

    return {
        "demand": demand,
        "sold": sold,
        "lost": demand - sold,
        "end_on_hand": end_on_hand,
        "stockout": demand > sold,
        "orders": orders,
        "arrival_day": arrival_day,
        "leftover": leftover,
    }


def summarize_simulation(result: dict) -> dict:
    """Pooled metrics over all series and days of a simulate_order_up_to result.

    fill_rate                 units sold / units demanded
    stockout_days, stockout_pct   series-days with demand > available (count, share of series-days)
    avg_inventory             mean end-of-day on-hand per series-day (units)
    avg_inventory_days        avg_inventory / mean daily demand per series-day (days of cover)
    leftover_per_series_week  mean on-hand left at the end of the day before a delivery arrives
                              (one value per series per review cycle; cycles whose delivery falls
                              outside the simulated days are excluded)
    units_ordered, units_demanded, units_sold, units_lost   totals
    """
    demand, sold = result["demand"], result["sold"]
    n_days, n_series = demand.shape
    total_demand, total_sold = float(demand.sum()), float(sold.sum())
    stockouts = int(result["stockout"].sum())
    avg_inv = float(result["end_on_hand"].mean())
    mean_demand = total_demand / demand.size
    leftover = result["leftover"]
    return {
        "fill_rate": total_sold / total_demand if total_demand > 0 else float("nan"),
        "stockout_days": stockouts,
        "stockout_pct": stockouts / demand.size,
        "avg_inventory": avg_inv,
        "avg_inventory_days": avg_inv / mean_demand if mean_demand > 0 else float("nan"),
        "leftover_per_series_week": float(np.nanmean(leftover)) if np.isfinite(leftover).any() else float("nan"),
        "units_ordered": float(result["orders"].sum()),
        "units_demanded": total_demand,
        "units_sold": total_sold,
        "units_lost": total_demand - total_sold,
        "series": n_series,
        "days": n_days,
    }
