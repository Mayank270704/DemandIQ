"""Backtest the baselines on the validation window and write a results table.

Usage: python scripts/run_baselines.py [path/to/train.csv]
Writes reports/baselines.md and reports/baselines.csv

Uses weekly rolling origins inside the validation period (Jul-Sep 2017), each
forecasting 30 days ahead. The test period (Oct-Dec 2017) is not touched.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from demandiq.backtest import backtest, to_wide  # noqa: E402
from demandiq.baselines import default_baselines  # noqa: E402
from demandiq.data import DEFAULT_PATH, load_sales  # noqa: E402
from demandiq.split import DEFAULT_SPLIT, rolling_origins  # noqa: E402

HORIZON = 30


def main(path: Path) -> None:
    df = load_sales(path)
    train, valid, _test = DEFAULT_SPLIT.apply(df)
    wide = to_wide(df[df["date"] <= DEFAULT_SPLIT.valid_end])  # never include test dates
    origins = rolling_origins(DEFAULT_SPLIT.train_end, DEFAULT_SPLIT.valid_end, HORIZON, step=7)

    results = backtest(wide, default_baselines(), origins, horizon=HORIZON)
    results.to_csv(ROOT / "reports" / "baselines.csv", index=False)

    table = results.pivot(index="model", columns="horizon_days", values="WAPE")
    table = table.sort_values(HORIZON)
    best = table.index[0]
    detail = results[results["horizon_days"] == HORIZON].set_index("model").loc[table.index]

    lines = [
        "# Baseline results",
        "",
        f"Source file: `{path.name}`  ",
        f"Backtest: {len(origins)} weekly origins from {origins[0].date()} to {origins[-1].date()}, "
        f"each forecasting {HORIZON} days, {wide.shape[1]} store-item series. Test period untouched.",
        "",
        "## WAPE by horizon (lower is better)",
        "",
        "| Model | Days 1-7 | Days 1-14 | Days 1-30 |",
        "|---|---|---|---|",
        *[f"| {m} | {r[7]:.1%} | {r[14]:.1%} | {r[30]:.1%} |" for m, r in table.iterrows()],
        "",
        f"## All metrics, days 1-{HORIZON}",
        "",
        "| Model | WAPE | MAE | RMSE | sMAPE | Bias |",
        "|---|---|---|---|---|---|",
        *[f"| {m} | {r.WAPE:.1%} | {r.MAE:.2f} | {r.RMSE:.2f} | {r.sMAPE:.2f} | {r.Bias:+.1%} |" for m, r in detail.iterrows()],
        "",
        f"**Best baseline: {best}** at {table.loc[best, HORIZON]:.1%} WAPE over 30 days. "
        "This is the number the ML models in step 2 have to beat.",
    ]
    out = ROOT / "reports" / "baselines.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH)
