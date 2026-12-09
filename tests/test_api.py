"""API and forecast-service tests on synthetic data (2 stores x 3 items), with the real model file.

models/*.txt is gitignored, so on a fresh clone the whole module is skipped. The interval and
inventory endpoint tests replace the library calls with canned outputs (shape, rounding, error
mapping); two more run the real quantile models, when their files exist.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "lgbm_raw.txt"
if not MODEL.exists():
    pytest.skip(
        f"{MODEL.relative_to(ROOT)} not found (gitignored); create it with 'python scripts/train_lgbm.py'",
        allow_module_level=True,
    )

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import make_synthetic  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from demandiq import forecast, intervals, inventory  # noqa: E402

LAST_DATE = "2017-12-31"  # make_synthetic covers 2013-01-01 .. 2017-12-31
QUANTILE_MODELS = [ROOT / "models" / "lgbm_q10_serve.txt", ROOT / "models" / "lgbm_q90_serve.txt"]
needs_quantile_models = pytest.mark.skipif(
    not all(p.exists() for p in QUANTILE_MODELS),
    reason="quantile models not found (gitignored); create them with 'python scripts/train_quantiles.py'",
)


@pytest.fixture(scope="module")
def synthetic_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("api") / "train.csv"
    make_synthetic.main(path, n_stores=2, n_items=3)
    return path


@pytest.fixture(scope="module")
def client(synthetic_csv):
    forecast.configure(data_path=synthetic_csv, model_path=MODEL)
    yield TestClient(app)
    forecast.configure()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model"] == "lgbm_raw"
    assert body["model_file_exists"] is True


def test_forecast_happy_path(client):
    r = client.get("/forecast", params={"store": 1, "item": 2})
    assert r.status_code == 200
    body = r.json()
    assert (body["store"], body["item"], body["horizon"]) == (1, 2, 30)
    assert body["origin"] == LAST_DATE
    assert body["model"] == "lgbm_raw"
    points = body["forecast"]
    assert len(points) == 30
    expected = pd.date_range(pd.Timestamp(LAST_DATE) + pd.Timedelta(days=1), periods=30, freq="D")
    assert [p["date"] for p in points] == [d.strftime("%Y-%m-%d") for d in expected]
    assert all(p["forecast"] >= 0 for p in points)
    assert sum(p["forecast"] for p in points) > 0
    assert all(round(p["forecast"], 2) == p["forecast"] for p in points)  # at most 2 decimals


def test_forecast_short_horizon(client):
    r = client.get("/forecast", params={"store": 2, "item": 3, "horizon": 5})
    assert r.status_code == 200
    assert len(r.json()["forecast"]) == 5


@pytest.mark.parametrize(
    "params",
    [
        {"store": 0, "item": 1},
        {"store": 11, "item": 1},
        {"store": 1, "item": 51},
        {"store": 1, "item": 1, "horizon": 0},
        {"store": 1, "item": 1, "horizon": 31},
        {"item": 1},
        {"store": "abc", "item": 1},
    ],
)
def test_forecast_invalid_params_give_422(client, params):
    assert client.get("/forecast", params=params).status_code == 422


def test_forecast_unknown_series_gives_404(client):
    r = client.get("/forecast", params={"store": 5, "item": 40})
    assert r.status_code == 404
    assert "store 5, item 40" in r.json()["detail"]


def test_forecast_missing_model_gives_503(client, synthetic_csv, tmp_path):
    forecast.configure(data_path=synthetic_csv, model_path=tmp_path / "missing.txt")
    try:
        r = client.get("/forecast", params={"store": 1, "item": 1})
        assert r.status_code == 503
        assert "train_lgbm.py" in r.json()["detail"]
    finally:
        forecast.configure(data_path=synthetic_csv, model_path=MODEL)


def test_metrics(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["test_period"] == {"start": "2017-10-01", "end": "2017-12-31"}
    assert body["chosen_model"] == "lgbm_raw"
    lgbm = "LightGBM final (lgbm_raw)"  # bold markers stripped in the first table
    assert body["all_metrics_days_1_30"][lgbm]["wape"] == pytest.approx(0.1047)
    assert body["all_metrics_days_1_30"][lgbm]["mae"] == pytest.approx(5.95)
    assert body["wape_by_horizon"][lgbm]["days_1_7"] == pytest.approx(0.103)
    assert body["validation_vs_test"][lgbm]["test_1_30"] == pytest.approx(0.105)


def test_service_functions(client):
    assert forecast.data_end() == pd.Timestamp(LAST_DATE)
    assert forecast.series() == [(s, i) for s in (1, 2) for i in (1, 2, 3)]
    hist = forecast.actuals(1, 1, days=10)
    assert len(hist) == 10 and hist[-1]["date"] == LAST_DATE
    assert all(isinstance(h["sales"], float) for h in hist)
    with pytest.raises(ValueError, match="horizon"):
        forecast.forecast(1, 1, horizon=31)
    with pytest.raises(ValueError, match="not a date in the data"):
        forecast.forecast(1, 1, origin="2018-06-01")
    with pytest.raises(ValueError, match="days of history"):
        forecast.forecast(1, 1, origin="2013-06-01")
    with pytest.raises(ValueError, match="store 9, item 1"):
        forecast.forecast(9, 1)


def test_forecast_uses_only_sales_up_to_origin(client, synthetic_csv, tmp_path):
    origin = "2016-06-30"
    before = forecast.forecast(1, 2, origin=origin)
    assert [p["date"] for p in before][:2] == ["2016-07-01", "2016-07-02"]

    df = pd.read_csv(synthetic_csv)
    df.loc[pd.to_datetime(df["date"]) > pd.Timestamp(origin), "sales"] = 9999
    tampered = tmp_path / "tampered.csv"
    df.to_csv(tampered, index=False)
    forecast.configure(data_path=tampered, model_path=MODEL)
    try:
        assert forecast.actuals(1, 2, end="2016-07-01", days=1)[0]["sales"] == 9999.0  # really tampered
        assert forecast.forecast(1, 2, origin=origin) == before
    finally:
        forecast.configure(data_path=synthetic_csv, model_path=MODEL)


# --- /forecast/intervals and /inventory/recommend ---------------------------------------------

def _canned_quantiles(store, item, origin=None, horizon=30, quantiles=intervals.QUANTILES):
    start = pd.Timestamp(origin) + pd.Timedelta(days=1)
    return [{"date": (start + pd.Timedelta(days=k)).strftime("%Y-%m-%d"),
             "p10": 10.123456 + k, "p50": 20.987654 + k, "p90": 30.005001 + k}
            for k in range(horizon)]


CANNED_RECOMMENDATION = {
    "store": 1, "item": 2, "origin": LAST_DATE,
    "lead_time_days": 3, "service_level": 0.975, "z": 1.959963984540054, "on_hand": 12.5,
    "lead_time_demand": 62.96296296, "sigma_daily": 7.81234567, "safety_stock": 26.52147,
    "reorder_point": 89.48443296, "order_quantity": 76.98443296,
    "forecast": [{"date": d, "p10": 10.111, "p50": 20.98765, "p90": 30.4449}
                 for d in ("2018-01-01", "2018-01-02", "2018-01-03")],
}


def _raiser(exc):
    def fake(*args, **kwargs):
        raise exc
    return fake


@pytest.mark.parametrize(
    "params",
    [
        {"store": 0, "item": 1},
        {"store": 11, "item": 1},
        {"store": 1, "item": 0},
        {"store": 1, "item": 51},
        {"store": 1, "item": 1, "horizon": 0},
        {"store": 1, "item": 1, "horizon": 31},
        {"item": 1},
        {"store": 1},
        {"store": 1, "item": 1, "horizon": "x"},
    ],
)
def test_intervals_invalid_params_give_422(client, params):
    assert client.get("/forecast/intervals", params=params).status_code == 422


@pytest.mark.parametrize(
    "params",
    [
        {"store": 0, "item": 1},
        {"store": 11, "item": 1},
        {"store": 1, "item": 51},
        {"item": 1},
        {"store": 1, "item": 1, "lead_time_days": 0},
        {"store": 1, "item": 1, "lead_time_days": 31},
        {"store": 1, "item": 1, "service_level": 0.49},
        {"store": 1, "item": 1, "service_level": 0.9991},
        {"store": 1, "item": 1, "service_level": 1},
        {"store": 1, "item": 1, "on_hand": -0.01},
        {"store": 1, "item": 1, "on_hand": "lots"},
    ],
)
def test_inventory_invalid_params_give_422(client, params):
    assert client.get("/inventory/recommend", params=params).status_code == 422


def test_intervals_shape_and_rounding(client, monkeypatch):
    calls = []

    def fake(store, item, origin=None, horizon=30, **kwargs):
        calls.append((store, item, pd.Timestamp(origin), horizon))
        return _canned_quantiles(store, item, origin, horizon)

    monkeypatch.setattr(intervals, "forecast_quantiles", fake)
    r = client.get("/forecast/intervals", params={"store": 1, "item": 2, "horizon": 4})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"store", "item", "origin", "horizon", "model", "intervals"}
    assert (body["store"], body["item"], body["horizon"], body["origin"]) == (1, 2, 4, LAST_DATE)
    assert body["model"] == "lgbm_raw"
    assert calls == [(1, 2, pd.Timestamp(LAST_DATE), 4)]
    points = body["intervals"]
    assert [p["date"] for p in points] == ["2018-01-01", "2018-01-02", "2018-01-03", "2018-01-04"]
    assert all(set(p) == {"date", "p10", "p50", "p90"} for p in points)
    assert points[0] == {"date": "2018-01-01", "p10": 10.12, "p50": 20.99, "p90": 30.01}
    assert points[3]["p50"] == 23.99


def test_intervals_default_horizon_is_30(client, monkeypatch):
    monkeypatch.setattr(intervals, "forecast_quantiles", _canned_quantiles)
    body = client.get("/forecast/intervals", params={"store": 2, "item": 3}).json()
    assert body["horizon"] == 30 and len(body["intervals"]) == 30


def test_inventory_shape_and_rounding(client, monkeypatch):
    calls = []

    def fake(store, item, **kwargs):
        calls.append((store, item, kwargs))
        return CANNED_RECOMMENDATION

    monkeypatch.setattr(inventory, "recommend", fake)
    r = client.get("/inventory/recommend",
                   params={"store": 1, "item": 2, "lead_time_days": 3, "service_level": 0.975, "on_hand": 12.5})
    assert r.status_code == 200
    body = r.json()
    assert calls == [(1, 2, {"lead_time_days": 3, "service_level": 0.975, "on_hand": 12.5})]
    assert set(body) == {"store", "item", "origin", "lead_time_days", "service_level", "z", "on_hand",
                         "lead_time_demand", "sigma_daily", "safety_stock", "reorder_point",
                         "order_quantity", "forecast"}
    assert (body["store"], body["item"], body["origin"], body["lead_time_days"]) == (1, 2, LAST_DATE, 3)
    assert body["service_level"] == 0.975  # not rounded to 2 decimals
    assert body["z"] == 1.96
    assert body["lead_time_demand"] == 62.96
    assert body["sigma_daily"] == 7.81
    assert body["safety_stock"] == 26.52
    assert body["reorder_point"] == 89.48
    assert body["order_quantity"] == 76.98
    assert body["on_hand"] == 12.5
    assert body["forecast"][0] == {"date": "2018-01-01", "p10": 10.11, "p50": 20.99, "p90": 30.44}
    assert len(body["forecast"]) == 3


def test_inventory_defaults(client, monkeypatch):
    calls = []

    def fake(store, item, **kwargs):
        calls.append(kwargs)
        return CANNED_RECOMMENDATION

    monkeypatch.setattr(inventory, "recommend", fake)
    assert client.get("/inventory/recommend", params={"store": 1, "item": 2}).status_code == 200
    assert calls == [{"lead_time_days": 7, "service_level": 0.95, "on_hand": 0.0}]


ERROR_CASES = [
    (forecast.UnknownSeriesError("No series for store 5, item 40 in the data"), 404, "store 5, item 40"),
    (FileNotFoundError("Quantile model not found. Run python scripts/train_quantiles.py"), 503, "train_quantiles.py"),
    (ValueError("origin 2018-06-01 is not a date in the data"), 400, "not a date in the data"),
]


@pytest.mark.parametrize("exc, status, text", ERROR_CASES)
def test_intervals_error_mapping(client, monkeypatch, exc, status, text):
    monkeypatch.setattr(intervals, "forecast_quantiles", _raiser(exc))
    r = client.get("/forecast/intervals", params={"store": 1, "item": 1})
    assert r.status_code == status
    assert text in r.json()["detail"]


@pytest.mark.parametrize("exc, status, text", ERROR_CASES)
def test_inventory_error_mapping(client, monkeypatch, exc, status, text):
    monkeypatch.setattr(inventory, "recommend", _raiser(exc))
    r = client.get("/inventory/recommend", params={"store": 1, "item": 1})
    assert r.status_code == status
    assert text in r.json()["detail"]


@needs_quantile_models
def test_intervals_real_models(client):
    r = client.get("/forecast/intervals", params={"store": 1, "item": 2, "horizon": 10})
    assert r.status_code == 200
    body = r.json()
    assert body["origin"] == LAST_DATE and body["model"] == "lgbm_raw"
    points = body["intervals"]
    assert len(points) == 10 and points[0]["date"] == "2018-01-01"
    assert all(0 <= p["p10"] <= p["p50"] <= p["p90"] for p in points)
    assert all(round(p[q], 2) == p[q] for p in points for q in ("p10", "p50", "p90"))
    assert any(p["p90"] > p["p10"] for p in points)
    point = client.get("/forecast", params={"store": 1, "item": 2, "horizon": 10}).json()["forecast"]
    # p50 is the point forecast (equal unless sorting moved it past a crossing quantile)
    assert sum(p["p50"] == f["forecast"] for p, f in zip(points, point)) >= 8


@needs_quantile_models
def test_inventory_real_models(client):
    r = client.get("/inventory/recommend",
                   params={"store": 2, "item": 1, "lead_time_days": 7, "service_level": 0.95, "on_hand": 20})
    assert r.status_code == 200
    body = r.json()
    assert body["origin"] == LAST_DATE and body["lead_time_days"] == 7
    assert len(body["forecast"]) == 7
    assert body["z"] == pytest.approx(1.6449, abs=1e-4)
    assert body["lead_time_demand"] == pytest.approx(sum(p["p50"] for p in body["forecast"]), abs=0.05)
    assert body["safety_stock"] >= 0
    assert body["reorder_point"] == pytest.approx(body["lead_time_demand"] + body["safety_stock"], abs=0.02)
    assert body["order_quantity"] == pytest.approx(max(0.0, body["reorder_point"] - 20), abs=0.02)
