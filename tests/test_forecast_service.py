"""Tests for demandiq.forecast that need neither the real data nor a trained model (they run in CI)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from demandiq import forecast as fc
from demandiq.features import MIN_HISTORY

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import make_synthetic  # noqa: E402

from api.main import app  # noqa: E402


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    """An empty models/ folder with only final_choice.json; model files are added per test."""
    (tmp_path / "final_choice.json").write_text(json.dumps({"chosen": "lgbm_raw", "target_mode": "raw"}))
    monkeypatch.setattr(fc, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(fc, "FINAL_CHOICE", tmp_path / "final_choice.json")
    fc.configure()
    yield tmp_path
    fc.configure()


def add_model(folder: Path, name: str, card: dict) -> None:
    (folder / f"{name}.txt").write_text("placeholder: model_info() only checks that the file exists")
    (folder / f"{name}.json").write_text(json.dumps(card))


def test_falls_back_to_chosen_model_without_serving_model(models_dir):
    add_model(models_dir, "lgbm_raw", {"target_mode": "raw", "training_origins": {"last_target_date": "2017-06-29"}})
    info = fc.model_info()
    assert info["name"] == "lgbm_raw"
    assert info["is_fallback"] is True
    assert info["trained_through"] == "2017-06-29"


def test_prefers_serving_model_when_present(models_dir):
    add_model(models_dir, "lgbm_raw", {"target_mode": "raw", "training_origins": {"last_target_date": "2017-06-29"}})
    add_model(models_dir, "lgbm_serve", {"target_mode": "raw", "last_target_date": "2017-12-30"})
    info = fc.model_info()
    assert info["name"] == "lgbm_serve"
    assert info["is_fallback"] is False
    assert info["trained_through"] == "2017-12-30"
    assert info["exists"] is True


def test_explicit_model_path_overrides_default(models_dir):
    add_model(models_dir, "lgbm_serve", {"target_mode": "raw", "last_target_date": "2017-12-30"})
    add_model(models_dir, "other", {"target_mode": "ratio"})
    fc.configure(model_path=models_dir / "other.txt")
    info = fc.model_info()
    assert (info["name"], info["target_mode"], info["is_fallback"]) == ("other", "ratio", False)


def test_health_reports_served_model(models_dir):
    add_model(models_dir, "lgbm_serve", {"target_mode": "raw", "last_target_date": "2017-12-30"})
    body = TestClient(app).get("/health").json()
    assert body["model"] == "lgbm_serve"
    assert body["model_is_fallback"] is False
    assert body["model_trained_through"] == "2017-12-30"


def test_missing_model_is_reported_not_raised(models_dir):
    info = fc.model_info()  # neither lgbm_serve.txt nor lgbm_raw.txt exists
    assert info["exists"] is False and info["is_fallback"] is True


@pytest.fixture
def synthetic_data(tmp_path):
    """2 stores x 3 items of synthetic sales (2013-01-01 .. 2017-12-31) and a model path that does
    not exist, so any test that reaches the model load fails loudly instead of using a real model."""
    path = tmp_path / "train.csv"
    make_synthetic.main(path, n_stores=2, n_items=3)
    fc.configure(data_path=path, model_path=tmp_path / "missing.txt")
    yield path
    fc.configure()


def test_first_date(synthetic_data):
    assert fc.first_date(1, 2) == pd.Timestamp("2013-01-01")
    with pytest.raises(fc.UnknownSeriesError, match="store 9, item 1"):
        fc.first_date(9, 1)


def test_earliest_origin_matches_forecast_history_check(synthetic_data):
    earliest = fc.first_date(1, 2) + pd.Timedelta(days=MIN_HISTORY - 1)
    # one day earlier: rejected by the history check, before any model is needed
    with pytest.raises(ValueError, match="days of history"):
        fc.forecast(1, 2, origin=earliest - pd.Timedelta(days=1))
    # the earliest origin passes the history check and only then needs the (missing) model
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        fc.forecast(1, 2, origin=earliest)
