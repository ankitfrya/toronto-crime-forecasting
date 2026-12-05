"""Turn the backtest results into forecast ranges for the dashboard.

Forecast errors grow roughly with the square root of the forecast level (as with
count data), so the range is: forecast + q * sqrt(forecast), where q is taken
from the backtest separately for each forecast horizon (1-6 months ahead).
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "processed" / "backtest_results.csv"
OUT = ROOT / "data" / "processed" / "forecast_intervals.csv"


def main():
    r = pd.read_csv(RESULTS)
    r["z"] = (r["actual"] - r["model"]) / np.sqrt(np.maximum(r["model"], 1))

    q = r.groupby("horizon")["z"].quantile([0.1, 0.9]).unstack()
    q.columns = ["q10", "q90"]
    q.round(4).reset_index().to_csv(OUT, index=False)
    print("Range multipliers by forecast horizon:")
    print(q.round(3))

    # Check: how often did actual values fall inside the range, by neighbourhood size?
    inside = (r["z"] >= r["horizon"].map(q["q10"])) & (r["z"] <= r["horizon"].map(q["q90"]))
    size = r.groupby("NEIGHBOURHOOD_158")["actual"].mean()
    r["size_group"] = pd.qcut(r["NEIGHBOURHOOD_158"].map(size), 4,
                              labels=["smallest", "small-mid", "large-mid", "largest"])
    print("\nShare of actual values inside the 80% range, by neighbourhood size:")
    print((inside.groupby(r["size_group"], observed=True).mean() * 100).round(1))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()