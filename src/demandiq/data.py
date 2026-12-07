"""Loading and validating the store-item daily sales data.

Expected schema (Kaggle "Store Item Demand Forecasting Challenge" train.csv):
    date (YYYY-MM-DD), store (int), item (int), sales (int, units sold)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["date", "store", "item", "sales"]
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "train.csv"


def load_sales(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Read the raw CSV, parse dates and sort by series then date."""
    df = pd.read_csv(path, parse_dates=["date"])
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[REQUIRED_COLUMNS].copy()
    df["store"] = df["store"].astype("int16")
    df["item"] = df["item"].astype("int16")
    df["sales"] = df["sales"].astype("float32")
    return df.sort_values(["store", "item", "date"]).reset_index(drop=True)


@dataclass
class ValidationReport:
    n_rows: int
    n_stores: int
    n_items: int
    n_series: int
    start: pd.Timestamp
    end: pd.Timestamp
    duplicate_rows: int
    missing_values: int
    negative_sales: int
    zero_sales: int
    series_with_gaps: int
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_markdown(self) -> str:
        rows = [
            ("Rows", f"{self.n_rows:,}"),
            ("Stores", self.n_stores),
            ("Items", self.n_items),
            ("Store-item series", self.n_series),
            ("Date range", f"{self.start.date()} to {self.end.date()}"),
            ("Duplicate (date, store, item) rows", self.duplicate_rows),
            ("Missing values", self.missing_values),
            ("Negative sales", self.negative_sales),
            ("Zero-sales days", f"{self.zero_sales:,}"),
            ("Series with missing dates", self.series_with_gaps),
        ]
        out = "| Check | Value |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows)
        out += "\n\n" + ("All checks passed." if self.ok else "Issues:\n" + "\n".join(f"- {i}" for i in self.issues))
        return out


def validate_sales(df: pd.DataFrame) -> ValidationReport:
    """Run data-quality checks. Returns a report; does not modify the data."""
    keys = ["date", "store", "item"]
    dupes = int(df.duplicated(keys).sum())
    missing = int(df[REQUIRED_COLUMNS].isna().sum().sum())
    negative = int((df["sales"] < 0).sum())
    zeros = int((df["sales"] == 0).sum())
    start, end = df["date"].min(), df["date"].max()
    expected_days = (end - start).days + 1
    per_series = df.groupby(["store", "item"])["date"].nunique()
    gaps = int((per_series < expected_days).sum())

    issues = []
    if dupes:
        issues.append(f"{dupes} duplicate (date, store, item) rows")
    if missing:
        issues.append(f"{missing} missing values")
    if negative:
        issues.append(f"{negative} negative sales values")
    if gaps:
        issues.append(f"{gaps} series are missing some dates")

    return ValidationReport(
        n_rows=len(df),
        n_stores=df["store"].nunique(),
        n_items=df["item"].nunique(),
        n_series=len(per_series),
        start=start,
        end=end,
        duplicate_rows=dupes,
        missing_values=missing,
        negative_sales=negative,
        zero_sales=zeros,
        series_with_gaps=gaps,
        issues=issues,
    )
