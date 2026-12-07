"""Exploratory data analysis: data checks, key patterns and charts.

Usage: python scripts/eda.py [path/to/train.csv]
Writes reports/eda_summary.md and reports/figures/*.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from demandiq.data import DEFAULT_PATH, load_sales, validate_sales  # noqa: E402

FIG = ROOT / "reports" / "figures"
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
INK, ACCENT, MUTED = "#1f2a37", "#2f6fdf", "#9aa4b2"


def style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK)
    ax.grid(axis="y", color="#e5e8ec", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)


def main(path: Path) -> None:
    df = load_sales(path)
    report = validate_sales(df)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.day_of_week

    # 1. Total daily sales with 28-day rolling mean
    daily = df.groupby("date")["sales"].sum()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(daily.index, daily.values, color=MUTED, linewidth=0.5, label="Daily total")
    ax.plot(daily.index, daily.rolling(28).mean(), color=ACCENT, linewidth=2, label="28-day average")
    style(ax, "Total daily sales, all stores and items", "Units")
    ax.legend(frameon=False)
    save(fig, "01_daily_total.png")

    # 2. Weekday profile (relative to average day)
    wd = df.groupby("weekday")["sales"].mean()
    wd_idx = wd / wd.mean()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(WEEKDAYS, wd_idx.values, color=ACCENT)
    ax.axhline(1, color=INK, linewidth=0.8)
    style(ax, "Sales by weekday (1.0 = average day)")
    save(fig, "02_weekday.png")

    # 3. Month-of-year profile
    mo = df.groupby("month")["sales"].mean()
    mo_idx = mo / mo.mean()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(MONTHS, mo_idx.values, color=ACCENT)
    ax.axhline(1, color=INK, linewidth=0.8)
    style(ax, "Sales by month (1.0 = average month)")
    save(fig, "03_month.png")

    # 4. Year totals and growth (only full years)
    days_per_year = df.groupby("year")["date"].nunique()
    full_years = days_per_year[days_per_year >= 365].index
    yr = df[df["year"].isin(full_years)].groupby("year")["sales"].sum()
    growth = yr.pct_change().dropna()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(yr.index.astype(str), yr.values / 1e6, color=ACCENT)
    style(ax, "Total sales per year", "Million units")
    save(fig, "04_yearly.png")

    # 5. Store and item volume spread
    store_tot = df.groupby("store")["sales"].sum().sort_values()
    item_tot = df.groupby("item")["sales"].sum().sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].barh(store_tot.index.astype(str), store_tot.values / 1e6, color=ACCENT)
    style(axes[0], "Total sales by store", None)
    axes[0].set_xlabel("Million units")
    axes[1].bar(range(len(item_tot)), item_tot.values / 1e6, color=ACCENT)
    style(axes[1], "Total sales by item (sorted)", "Million units")
    axes[1].set_xticks([])
    save(fig, "05_store_item.png")

    # Is demand multiplicative (store effect x item effect)? Check whether each item's
    # share of a store's sales is the same in every store.
    st_it = df.groupby(["store", "item"])["sales"].sum().unstack("item")
    shares = st_it.div(st_it.sum(axis=1), axis=0)
    share_cv = (shares.std() / shares.mean()).mean()

    # Distribution of a typical series' daily sales
    series_mean = df.groupby(["store", "item"])["sales"].mean()

    lines = [
        "# EDA summary",
        "",
        f"Source file: `{path.name}`",
        "",
        "## Data checks",
        "",
        report.to_markdown(),
        "",
        "## Key patterns",
        "",
        f"- **Weekly cycle:** the strongest day is {WEEKDAYS[int(wd_idx.idxmax())]} at {wd_idx.max():.2f}x an average day; "
        f"the weakest is {WEEKDAYS[int(wd_idx.idxmin())]} at {wd_idx.min():.2f}x.",
        f"- **Yearly cycle:** peak month is {MONTHS[int(mo_idx.idxmax()) - 1]} ({mo_idx.max():.2f}x average); "
        f"lowest is {MONTHS[int(mo_idx.idxmin()) - 1]} ({mo_idx.min():.2f}x).",
        "- **Trend:** year-over-year growth " + ", ".join(f"{y}: {g:+.1%}" for y, g in growth.items()) + ".",
        f"- **Stores:** the largest store sells {store_tot.max() / store_tot.min():.1f}x the smallest.",
        f"- **Items:** the best-selling item sells {item_tot.max() / item_tot.min():.1f}x the slowest.",
        f"- **Series level:** average daily sales per store-item range from {series_mean.min():.1f} to {series_mean.max():.1f} units "
        f"(median {series_mean.median():.1f}).",
        f"- **Structure:** an item's share of a store's sales varies by only {share_cv:.1%} (mean coefficient of variation) "
        "across stores. Low values mean demand is close to *store effect x item effect x calendar*, "
        "so one global model across all series should work well.",
        "",
        "## Charts",
        "",
        "![Daily total](figures/01_daily_total.png)",
        "![Weekday](figures/02_weekday.png)",
        "![Month](figures/03_month.png)",
        "![Yearly](figures/04_yearly.png)",
        "![Stores and items](figures/05_store_item.png)",
        "",
        "## What this means for modelling",
        "",
        "- Weekday and month must be features; yearly lags (364 days) are likely strong.",
        "- The trend means flat baselines (moving averages) will under-forecast later periods.",
        "- Store and item IDs carry real signal; a global model can share patterns across all series.",
    ]
    out = ROOT / "reports" / "eda_summary.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out} and figures to {FIG}")
    if not report.ok:
        print("Data issues found:", *report.issues, sep="\n- ")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH)
