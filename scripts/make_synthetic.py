"""Generate a synthetic file with the same schema as the Kaggle train.csv.

Only for testing the pipeline before the real data is downloaded. Results on this
file mean nothing; never report them.

Usage: python scripts/make_synthetic.py data/raw/synthetic_train.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(out: Path, n_stores: int = 10, n_items: int = 50, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2013-01-01", "2017-12-31", freq="D")
    t = np.arange(len(dates))
    weekly = np.array([0.8, 0.95, 0.95, 1.0, 1.05, 1.15, 1.2])[dates.day_of_week]
    yearly = 1 + 0.25 * np.sin(2 * np.pi * (dates.day_of_year - 80) / 365.25)
    trend = 1 + 0.08 * t / 365.25
    frames = []
    for s in range(1, n_stores + 1):
        s_level = rng.uniform(0.6, 1.4)
        for i in range(1, n_items + 1):
            lam = 20 * s_level * rng.uniform(0.5, 2.5) * weekly * yearly * trend
            frames.append(pd.DataFrame({"date": dates, "store": s, "item": i, "sales": rng.poisson(lam)}))
    df = pd.concat(frames)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/synthetic_train.csv"))
