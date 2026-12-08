"""API and forecast-service tests on synthetic data (2 stores x 3 items), with the real model file.

models/*.txt is gitignored, so on a fresh clone the whole module is skipped.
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
from demandiq import forecast  # noqa: E402

LAST_DATE = "2017-12-31"  # make_synthetic covers 2013-01-01 .. 2017-12-31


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
