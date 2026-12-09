"""DemandIQ dashboard: 30-day demand forecasts for any store-item series.

Run from the repo root:
    streamlit run app/dashboard.py

Needs data/raw/train.csv and the trained final model (see src/demandiq/forecast.py for
how to create them). Pick an earlier forecast origin in the sidebar to compare a past
forecast with what actually sold.

Optional: the p10 / p90 quantile models (python scripts/train_quantiles.py) add an 80%
prediction band to the chart and power the Inventory tab. Without them the dashboard shows
the point forecast only.
"""
import re
import sys
from datetime import date
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from demandiq import intervals, inventory  # noqa: E402
from demandiq.features import MIN_HISTORY  # noqa: E402
from demandiq.forecast import actuals, data_end, first_date, forecast, model_info, series  # noqa: E402

INK, ACCENT, MUTED = "#1f2a37", "#2f6fdf", "#9aa4b2"
REPORT = ROOT / "reports" / "test_results.md"
FIGURES = ROOT / "reports" / "figures"
HISTORY_DAYS = 90  # actuals shown before the origin
MAX_HORIZON = 30

FIGURE_CAPTIONS = {
    "01_daily_total.png": "Total daily sales across all stores and items, with the 28-day average: "
                          "a strong yearly cycle on top of an upward trend.",
    "02_weekday.png": "Sales by weekday relative to an average day: weekends sell most, Monday least.",
    "03_month.png": "Sales by month relative to an average month: summer peak, January low.",
    "04_yearly.png": "Total sales per year: demand grows every year, so flat baselines under-forecast.",
    "05_store_item.png": "Total sales by store and by item: store and item IDs carry real signal.",
    "06_lgbm_by_horizon.png": "Validation: LightGBM v1 WAPE and bias by horizon day, "
                              "against the best baseline (weekday mean, last 4 weeks).",
    "07_feature_importance.png": "Top 15 features by gain: last-year features dominate.",
    "08_test_by_horizon.png": "Test: final LightGBM WAPE and bias by horizon day, "
                              "against the weekday mean of the last 4 weeks.",
}
FIGURE_TABS = {
    "01_daily_total.png": "Daily total",
    "02_weekday.png": "Weekday",
    "03_month.png": "Month",
    "04_yearly.png": "Yearly",
    "05_store_item.png": "Stores and items",
    "06_lgbm_by_horizon.png": "Validation by horizon",
    "07_feature_importance.png": "Feature importance",
    "08_test_by_horizon.png": "Test by horizon",
}


# ---------------------------------------------------------------------------
# Cached data access (st.cache_data does not cache exceptions, so errors re-raise)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_data_end() -> pd.Timestamp:
    return pd.Timestamp(data_end())


@st.cache_data(show_spinner=False)
def get_series() -> list[tuple[int, int]]:
    return [(int(s), int(i)) for s, i in series()]


@st.cache_data(show_spinner="Forecasting...")
def get_forecast(store: int, item: int, origin: str, horizon: int) -> pd.DataFrame:
    df = pd.DataFrame(forecast(store, item, origin=pd.Timestamp(origin), horizon=horizon))
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner="Computing prediction intervals...")
def get_intervals(store: int, item: int, origin: str, horizon: int) -> pd.DataFrame:
    df = pd.DataFrame(intervals.forecast_quantiles(store, item, origin=pd.Timestamp(origin), horizon=horizon))
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner="Computing the recommendation...")
def get_recommendation(store: int, item: int, origin: str, lead_time_days: int,
                       service_level: float, on_hand: float) -> dict:
    return inventory.recommend(store, item, lead_time_days=lead_time_days, service_level=service_level,
                               on_hand=on_hand, origin=pd.Timestamp(origin))


@st.cache_data(show_spinner=False)
def get_trained_through() -> pd.Timestamp | None:
    """Last training target date of the served point model (None if its card does not say)."""
    value = model_info().get("trained_through")
    return pd.Timestamp(value) if value else None


# Raised by the interval / inventory layer when it cannot run: the quantile models are missing
# (FileNotFoundError), the module is not implemented yet (NotImplementedError), or a bad request.
OPTIONAL_ERRORS = (FileNotFoundError, NotImplementedError, ValueError)


@st.cache_data(show_spinner=False)
def get_actuals(store: int, item: int, end: str, days: int) -> pd.DataFrame:
    df = pd.DataFrame(actuals(store, item, end=pd.Timestamp(end), days=days))
    if df.empty:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "sales": pd.Series(dtype=float)})
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner=False)
def first_valid_origin(store: int, item: int) -> pd.Timestamp:
    """Earliest origin with MIN_HISTORY days of history up to and including it."""
    return pd.Timestamp(first_date(store, item)) + pd.Timedelta(days=MIN_HISTORY - 1)


# ---------------------------------------------------------------------------
# Report parsing
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_test_wape(path: str, mtime: float) -> pd.DataFrame | None:
    """Parse the table under '## WAPE by horizon, test' in reports/test_results.md.

    `mtime` is only part of the cache key, so an updated report is re-read.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    start = next((k for k, line in enumerate(lines) if line.startswith("## WAPE by horizon, test")), None)
    if start is None:
        return None
    rows = []
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        if not line.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue  # separator row
        rows.append(cells)
    if len(rows) < 2:
        return None
    return pd.DataFrame(rows[1:], columns=rows[0])


def wape(actual: pd.Series, fcst: pd.Series) -> float | None:
    total = actual.abs().sum()
    return None if total == 0 else float((actual - fcst).abs().sum() / total)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="DemandIQ forecasts", layout="wide")

test_wape = load_test_wape(str(REPORT), REPORT.stat().st_mtime) if REPORT.exists() else None
lgbm_row = None
if test_wape is not None:
    is_lgbm = test_wape.iloc[:, 0].str.contains("LightGBM", case=False)
    if is_lgbm.any():
        lgbm_row = test_wape[is_lgbm].iloc[0]

st.title("DemandIQ: store-item demand forecasts")
headline = ("One global LightGBM model over all 500 store-item series, forecasting each of the "
            "next 30 days directly")
if lgbm_row is not None and "Days 1-30" in lgbm_row.index:
    headline += f"; final test WAPE {lgbm_row['Days 1-30']} over days 1-30."
else:
    headline += "."
st.caption(headline)

try:
    end = get_data_end()
    pairs = get_series()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

# Sidebar ------------------------------------------------------------------
with st.sidebar:
    st.header("Series")
    stores = sorted({s for s, _ in pairs})
    store = st.selectbox("Store", stores)
    items = sorted({i for s, i in pairs if s == store})
    item = st.selectbox("Item", items)

    st.header("Forecast")
    min_origin = first_valid_origin(store, item)
    origin_date = st.date_input(
        "Forecast origin (last known day)",
        value=end.date(),
        min_value=min_origin.date(),
        max_value=end.date(),
        help="Defaults to the last day in the data. Pick an earlier day to compare the "
             "forecast with what actually sold.",
    )
    horizon = st.slider("Horizon (days)", 1, MAX_HORIZON, MAX_HORIZON)

origin = pd.Timestamp(origin_date if isinstance(origin_date, date) else end)

# Forecast + actuals --------------------------------------------------------
try:
    fc = get_forecast(store, item, origin.strftime("%Y-%m-%d"), horizon)
    hist = get_actuals(store, item, origin.strftime("%Y-%m-%d"), HISTORY_DAYS)
    after = pd.DataFrame(columns=["date", "sales"])
    if origin < end:
        after_end = min(origin + pd.Timedelta(days=horizon), end)
        after = get_actuals(store, item, after_end.strftime("%Y-%m-%d"), (after_end - origin).days)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
except ValueError as exc:
    st.warning(f"Cannot forecast store {store}, item {item} from {origin.date()}: {exc}")
    st.stop()

band, band_error = None, None
try:
    band = get_intervals(store, item, origin.strftime("%Y-%m-%d"), horizon)
except OPTIONAL_ERRORS as exc:
    band_error = exc

table = fc.merge(after.rename(columns={"sales": "actual"}), on="date", how="left")
if band is not None:
    table = table.merge(band[["date", "p10", "p90"]], on="date", how="left")
trained_through = get_trained_through()
st.subheader(f"Store {store}, item {item}: {horizon}-day forecast from {origin.date()}")
forecast_tab, inventory_tab = st.tabs(["Forecast", "Inventory"])

with forecast_tab:
    # Metrics row
    cols = st.columns(3)
    cols[0].metric(f"Forecast total, {horizon} days", f"{fc['forecast'].sum():,.0f} units")
    cols[1].metric(f"Actual total, last {HISTORY_DAYS} days", f"{hist['sales'].sum():,.0f} units")
    matched = table.dropna(subset=["actual"])
    if not matched.empty:
        score = wape(matched["actual"], matched["forecast"])
        label = "WAPE over the forecast window"
        if len(matched) < len(table):
            label += f" ({len(matched)} of {len(table)} days have actuals)"
        cols[2].metric(label, "n/a" if score is None else f"{score:.1%}",
                       help="sum |actual - forecast| / sum actual")
    else:
        cols[2].metric("WAPE over the forecast window", "n/a",
                       help="Pick an origin before the last day in the data to score the forecast.")
    if origin < end and (trained_through is None or origin < trained_through):
        # The served model was refit on (almost) all the data, so these days were in its training set.
        through = f"through {trained_through.date()}" if trained_through is not None else "on data up to the last day"
        st.caption(f"In-sample: the served model was trained on data {through}, so the WAPE above "
                   "is optimistic. For out-of-sample accuracy see the test results below "
                   "(reports/test_results.md).")

    # Chart
    actual_line = pd.concat([hist, after], ignore_index=True).drop_duplicates("date").assign(series="Actual")
    chart_data = pd.concat(
        [actual_line.rename(columns={"sales": "units"}),
         fc.rename(columns={"forecast": "units"}).assign(series="Forecast")],
        ignore_index=True,
    )
    colour = alt.Color("series:N", title=None,
                       scale=alt.Scale(domain=["Actual", "Forecast"], range=[INK, ACCENT]),
                       legend=alt.Legend(orient="top-left"))
    lines = alt.Chart(chart_data).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("units:Q", title="Units sold"),
        color=colour,
        tooltip=[alt.Tooltip("date:T"), "series:N", alt.Tooltip("units:Q", format=",.2f")],
    )
    points = alt.Chart(chart_data[chart_data["series"] == "Forecast"]).mark_point(
        filled=True, size=30, color=ACCENT).encode(x="date:T", y="units:Q")
    rule = alt.Chart(pd.DataFrame({"date": [origin], "label": ["origin"]})).mark_rule(
        color=MUTED, strokeDash=[4, 4], strokeWidth=1.5).encode(
        x="date:T", tooltip=[alt.Tooltip("date:T", title="Forecast origin")])
    layers = [lines, points, rule]
    if band is not None:
        area = alt.Chart(band).mark_area(color=ACCENT, opacity=0.15).encode(
            x="date:T",
            y="p10:Q",
            y2="p90:Q",
            tooltip=[alt.Tooltip("date:T"), alt.Tooltip("p10:Q", title="p10", format=",.2f"),
                     alt.Tooltip("p50:Q", title="p50", format=",.2f"),
                     alt.Tooltip("p90:Q", title="p90", format=",.2f")],
        )
        layers.insert(0, area)
    st.altair_chart(alt.layer(*layers).properties(height=380), width="stretch")
    if origin < end:
        caption = ("Grey dashed line: forecast origin. The model only sees sales up to that day; "
                   "the actual line after it shows what really sold.")
    else:
        caption = "Grey dashed line: forecast origin (the last day in the data)."
    if band is not None:
        caption += " Shaded band: p10 to p90, an 80% prediction interval for each day."
    st.caption(caption)
    if band_error is not None:
        if isinstance(band_error, NotImplementedError):
            reason = "the interval module is not implemented yet"
        elif isinstance(band_error, FileNotFoundError):
            reason = "the quantile models are missing; create them with python scripts/train_quantiles.py"
        else:
            reason = str(band_error)
        st.caption(f"No prediction band: {reason}.")

    # Forecast table + download
    with st.expander("Forecast values", expanded=False):
        show = table.assign(date=table["date"].dt.strftime("%Y-%m-%d"))
        if show["actual"].isna().all():
            show = show.drop(columns="actual")
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={"forecast": st.column_config.NumberColumn(format="%.2f"),
                                    "p10": st.column_config.NumberColumn(format="%.2f"),
                                    "p90": st.column_config.NumberColumn(format="%.2f"),
                                    "actual": st.column_config.NumberColumn(format="%.0f")})
        st.download_button("Download CSV",
                           show.round({"forecast": 2, "p10": 2, "p90": 2}).to_csv(index=False).encode("utf-8"),
                           file_name=f"forecast_store{store}_item{item}_{origin.date()}_h{horizon}.csv",
                           mime="text/csv")

# Inventory -------------------------------------------------------------------
with inventory_tab:
    st.markdown(f"Reorder recommendation for store {store}, item {item}, ordering on {origin.date()} "
                "(the forecast origin in the sidebar).")
    c1, c2, c3 = st.columns(3)
    lead_time = c1.slider("Lead time (days)", 1, MAX_HORIZON, 7, key="lead_time",
                          help="Days between placing an order and receiving it.")
    service_level = c2.slider("Service level", 0.80, 0.99, 0.95, step=0.01, key="service_level",
                              help="Target probability of not running out before the order arrives.")
    on_hand = c3.number_input("On-hand units", min_value=0.0, value=0.0, step=1.0, key="on_hand")
    try:
        rec = get_recommendation(store, item, origin.strftime("%Y-%m-%d"), int(lead_time),
                                 round(float(service_level), 3), float(on_hand))
    except OPTIONAL_ERRORS as exc:
        rec = None
        if isinstance(exc, NotImplementedError):
            st.info("Inventory recommendations are not available yet: the inventory or interval "
                    "module is not implemented.")
        elif isinstance(exc, FileNotFoundError):
            st.info(f"Inventory recommendations need the quantile models. {exc}")
        else:
            st.warning(f"Cannot compute a recommendation: {exc}")
    if rec is not None:
        m = st.columns(4)
        m[0].metric(f"Lead-time demand, {rec['lead_time_days']} days", f"{rec['lead_time_demand']:,.1f} units")
        m[1].metric("Safety stock", f"{rec['safety_stock']:,.1f} units")
        m[2].metric("Reorder point", f"{rec['reorder_point']:,.1f} units")
        m[3].metric("Order quantity", f"{rec['order_quantity']:,.1f} units",
                    help="Order this much now to bring stock up to the reorder point.")
        st.caption(
            f"Lead-time demand is the sum of the daily p50 forecasts over the lead time; safety stock = "
            f"z x sigma x sqrt(lead time), with z = {rec['z']:.3f} for a {rec['service_level']:.0%} service "
            f"level and sigma = {rec['sigma_daily']:.2f} units, the daily spread from the 80% interval "
            "((p90 - p10) / 2.563, averaged).  \n"
            f"Reorder point = lead-time demand + safety stock; order quantity = max(0, reorder point - "
            f"on hand) = max(0, {rec['reorder_point']:,.1f} - {rec['on_hand']:,.1f})."
        )
        with st.expander("Forecast over the lead time", expanded=False):
            st.dataframe(pd.DataFrame(rec["forecast"]), hide_index=True, width="stretch",
                         column_config={q: st.column_config.NumberColumn(format="%.2f")
                                        for q in ("p10", "p50", "p90")})

# Test results ---------------------------------------------------------------
st.subheader("Test WAPE by model (lower is better)")
if test_wape is None:
    st.info("reports/test_results.md not found (or it has no 'WAPE by horizon, test' table). "
            "Run scripts/evaluate_test.py to create it.")
else:
    def highlight(row: pd.Series) -> list[str]:
        on = "LightGBM" in str(row.iloc[0])
        return [f"background-color: #e6efff; color: {INK}; font-weight: 600" if on else ""] * len(row)

    st.dataframe(test_wape.style.apply(highlight, axis=1), hide_index=True, width="stretch")
    st.caption("Test period 2017-10-01 .. 2017-12-31: 9 weekly origins x 500 series, "
               "scored once. Source: reports/test_results.md")

# Figures ---------------------------------------------------------------------
st.subheader("Analysis and model figures")
figures = sorted(FIGURES.glob("*.png")) if FIGURES.exists() else []
if not figures:
    st.info("No figures in reports/figures yet. Run scripts/eda.py, scripts/train_lgbm.py "
            "and scripts/evaluate_test.py to create them.")
else:
    names = [FIGURE_TABS.get(f.name, f.stem) for f in figures]
    for tab, path in zip(st.tabs(names), figures):
        with tab:
            st.image(str(path), caption=FIGURE_CAPTIONS.get(path.name), width="stretch")
