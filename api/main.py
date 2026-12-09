"""DemandIQ forecast API.

Run from the repo root:  uvicorn api.main:app --reload

Endpoints
  GET /health                          liveness, which model is served and whether its file exists (no model load)
  GET /forecast?store=&item=&horizon=  LightGBM forecast for one store-item series from the last data date (units, 2 decimals)
  GET /forecast/intervals?store=&item=&horizon=
                                       daily p10 / p50 / p90 from the last data date (demandiq.intervals; 2 decimals).
                                       p50 is the served point forecast, p10/p90 come from the quantile models
  GET /inventory/recommend?store=&item=&lead_time_days=&service_level=&on_hand=
                                       reorder point, safety stock and order quantity over the lead time
                                       (demandiq.inventory; 2 decimals, z 4), with the p10/p50/p90 forecast used
  GET /metrics                         the one-time test results from reports/test_results.md, as JSON

Errors: 422 invalid parameters, 404 unknown store-item series, 503 a model or data file is missing
(the detail says how to create it), 400 any other invalid request.

The data and the models are loaded lazily on the first request that needs them.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from demandiq import forecast as fc  # noqa: E402
from demandiq import intervals as iv  # noqa: E402
from demandiq import inventory as inv  # noqa: E402

TEST_RESULTS = ROOT / "reports" / "test_results.md"
METRIC_SECTIONS = {
    "wape_by_horizon": "WAPE by horizon, test",
    "all_metrics_days_1_30": "All metrics, days 1-30, test",
    "validation_vs_test": "Validation vs test WAPE",
}

app = FastAPI(
    title="DemandIQ",
    description="Store-item daily demand forecasts (LightGBM, direct multi-horizon, up to 30 days).",
    version="0.1.0",
)


class Health(BaseModel):
    status: str
    model: str                    # the served model, e.g. "lgbm_serve"
    model_is_fallback: bool       # True if lgbm_serve is missing and the validation model is served
    model_trained_through: str | None  # last training target date from the model card
    target_mode: str
    model_file_exists: bool
    data_file_exists: bool


class ForecastPoint(BaseModel):
    date: str
    forecast: float


class ForecastResponse(BaseModel):
    store: int
    item: int
    origin: str
    horizon: int
    model: str
    forecast: list[ForecastPoint]


@app.get("/health", response_model=Health)
def health() -> Health:
    info = fc.model_info()
    return Health(
        status="ok",
        model=info["name"],
        model_is_fallback=info["is_fallback"],
        model_trained_through=info["trained_through"],
        target_mode=info["target_mode"],
        model_file_exists=info["exists"],
        data_file_exists=fc.data_path().exists(),
    )


@app.get("/forecast", response_model=ForecastResponse)
def get_forecast(
    store: int = Query(..., ge=1, le=10, description="Store id, 1-10"),
    item: int = Query(..., ge=1, le=50, description="Item id, 1-50"),
    horizon: int = Query(fc.MAX_FORECAST_HORIZON, ge=1, le=fc.MAX_FORECAST_HORIZON, description="Days ahead"),
) -> ForecastResponse:
    try:
        points = fc.forecast(store, item, horizon=horizon)
        origin = fc.data_end()
    except fc.UnknownSeriesError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return ForecastResponse(
        store=store,
        item=item,
        origin=origin.strftime("%Y-%m-%d"),
        horizon=horizon,
        model=fc.model_info()["name"],
        # rounded here, not in fc.forecast(), which stays at full precision
        forecast=[ForecastPoint(date=p["date"], forecast=round(p["forecast"], 2)) for p in points],
    )


# --- /forecast/intervals and /inventory/recommend --------------------------------------------

class IntervalPoint(BaseModel):
    date: str
    p10: float
    p50: float
    p90: float


class IntervalsResponse(BaseModel):
    store: int
    item: int
    origin: str
    horizon: int
    model: str  # the served point model, which gives p50
    intervals: list[IntervalPoint]


class InventoryResponse(BaseModel):
    store: int
    item: int
    origin: str
    lead_time_days: int
    service_level: float
    z: float
    on_hand: float
    lead_time_demand: float
    sigma_daily: float
    safety_stock: float
    reorder_point: float
    order_quantity: float
    forecast: list[IntervalPoint]


def _http_error(e: Exception) -> HTTPException:
    """The library's errors as HTTP errors (UnknownSeriesError is a ValueError, so it goes first)."""
    if isinstance(e, fc.UnknownSeriesError):
        return HTTPException(status_code=404, detail=str(e))
    if isinstance(e, FileNotFoundError):
        return HTTPException(status_code=503, detail=str(e))
    if isinstance(e, NotImplementedError):
        return HTTPException(status_code=501, detail=f"Not implemented yet: {e}")
    return HTTPException(status_code=400, detail=str(e))


def _round_points(points: list[dict]) -> list[IntervalPoint]:
    return [IntervalPoint(date=p["date"], p10=round(p["p10"], 2), p50=round(p["p50"], 2), p90=round(p["p90"], 2))
            for p in points]


@app.get("/forecast/intervals", response_model=IntervalsResponse)
def get_forecast_intervals(
    store: int = Query(..., ge=1, le=10, description="Store id, 1-10"),
    item: int = Query(..., ge=1, le=50, description="Item id, 1-50"),
    horizon: int = Query(fc.MAX_FORECAST_HORIZON, ge=1, le=fc.MAX_FORECAST_HORIZON, description="Days ahead"),
) -> IntervalsResponse:
    try:
        origin = fc.data_end()
        points = iv.forecast_quantiles(store, item, origin=origin, horizon=horizon)
    except (ValueError, FileNotFoundError, NotImplementedError) as e:
        raise _http_error(e) from e
    return IntervalsResponse(
        store=store,
        item=item,
        origin=origin.strftime("%Y-%m-%d"),
        horizon=horizon,
        model=fc.model_info()["name"],
        intervals=_round_points(points),  # the library returns full precision
    )


@app.get("/inventory/recommend", response_model=InventoryResponse)
def get_inventory_recommendation(
    store: int = Query(..., ge=1, le=10, description="Store id, 1-10"),
    item: int = Query(..., ge=1, le=50, description="Item id, 1-50"),
    lead_time_days: int = Query(7, ge=1, le=fc.MAX_FORECAST_HORIZON, description="Replenishment lead time, days"),
    service_level: float = Query(0.95, ge=0.5, le=0.999, description="Target probability of no stock-out"),
    on_hand: float = Query(0.0, ge=0, description="Units currently on hand"),
) -> InventoryResponse:
    try:
        rec = inv.recommend(store, item, lead_time_days=lead_time_days, service_level=service_level,
                            on_hand=on_hand)
    except (ValueError, FileNotFoundError, NotImplementedError) as e:
        raise _http_error(e) from e
    return InventoryResponse(
        store=int(rec["store"]),
        item=int(rec["item"]),
        origin=str(rec["origin"]),
        lead_time_days=int(rec["lead_time_days"]),
        service_level=round(float(rec["service_level"]), 4),
        z=round(float(rec["z"]), 4),
        **{k: round(float(rec[k]), 2) for k in ("on_hand", "lead_time_demand", "sigma_daily",
                                                "safety_stock", "reorder_point", "order_quantity")},
        forecast=_round_points(rec["forecast"]),
    )


# --- /metrics: parse the markdown report ------------------------------------------------------

def _cell_value(text: str) -> float | str:
    """'10.3%' -> 0.103, '-0.4%' -> -0.004, '5.95' -> 5.95; anything else stays a string."""
    text = text.strip()
    try:
        if text.endswith("%"):
            return round(float(text[:-1]) / 100, 10)
        return float(text)
    except ValueError:
        return text


def _key(header: str) -> str:
    """'Days 1-7' -> 'days_1_7', 'WAPE' -> 'wape'."""
    return re.sub(r"[^a-z0-9]+", "_", header.lower()).strip("_")


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _parse_sections(markdown: str) -> dict[str, dict[str, dict[str, float | str]]]:
    """First table under each '## ' heading, as {model name: {column: value}}."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in markdown.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)

    tables = {}
    for heading, lines in sections.items():
        rows = [ln for ln in lines if ln.strip().startswith("|")]
        if len(rows) < 2:
            continue
        header = [_key(h) for h in _split_row(rows[0])[1:]]
        table = {}
        for ln in rows[2:]:  # skip the |---| separator
            cells = _split_row(ln)
            name = cells[0].replace("**", "").strip()
            table[name] = {col: _cell_value(v) for col, v in zip(header, cells[1:])}
        tables[heading] = table
    return tables


def parse_test_results(markdown: str) -> dict:
    tables = _parse_sections(markdown)
    out: dict = {}
    period = re.search(r"Test period (\d{4}-\d{2}-\d{2}) \.\. (\d{4}-\d{2}-\d{2})", markdown)
    if period:
        out["test_period"] = {"start": period.group(1), "end": period.group(2)}
    chosen = fc.final_choice().get("chosen")
    if chosen:
        out["chosen_model"] = chosen
    for key, prefix in METRIC_SECTIONS.items():
        heading = next((h for h in tables if h.startswith(prefix)), None)
        out[key] = tables[heading] if heading else {}
    return out


@app.get("/metrics")
def metrics() -> dict:
    if not TEST_RESULTS.exists():
        raise HTTPException(
            status_code=503,
            detail=f"{TEST_RESULTS.relative_to(ROOT)} not found. Create it with 'python scripts/evaluate_test.py'.",
        )
    return {"source": "reports/test_results.md", **parse_test_results(TEST_RESULTS.read_text(encoding="utf-8"))}
