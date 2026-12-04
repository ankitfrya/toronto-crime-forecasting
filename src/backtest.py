"""Rolling-origin backtest of the six-month recursive forecast.

For every past origin month the model is retrained using only data up to that
month, then forecasts the next 6 months for all neighbourhoods. Forecasts are
compared with what actually happened and with simple baselines.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "monthly_neighbourhood_crime.csv"
OUT = ROOT / "data" / "processed" / "backtest_results.csv"

FEATURES = ["lag_1", "lag_2", "lag_3", "lag_12", "rolling_mean_3", "rolling_mean_12", "month"]
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

HORIZON = 6
FIRST_ORIGIN = "2022-12-01"   # earliest forecast origin tested


def build_training_rows(wide):
    """Same features as src/run_forecasting.py, built from a months x neighbourhoods table."""
    parts = {
        "lag_1": wide.shift(1), "lag_2": wide.shift(2), "lag_3": wide.shift(3), "lag_12": wide.shift(12),
        "rolling_mean_3": wide.shift(1).rolling(3).mean(),
        "rolling_mean_12": wide.shift(1).rolling(12).mean(),
    }
    frames = {k: v.stack() for k, v in parts.items()}
    df = pd.DataFrame(frames)
    df["crime_count"] = wide.stack()
    df = df.reset_index()
    df.columns = ["OCC_DATE", "NEIGHBOURHOOD_158"] + list(df.columns[2:])
    df["month"] = df["OCC_DATE"].dt.month
    return df.dropna()


def recursive_forecast(model, history, origin):
    """history: array (months x neighbourhoods) ending at the origin month."""
    hist = [row for row in history]
    preds = []
    for h in range(1, HORIZON + 1):
        arr = np.array(hist)
        month = (origin + pd.DateOffset(months=h)).month
        X = pd.DataFrame({
            "lag_1": arr[-1], "lag_2": arr[-2], "lag_3": arr[-3], "lag_12": arr[-12],
            "rolling_mean_3": arr[-3:].mean(axis=0), "rolling_mean_12": arr[-12:].mean(axis=0),
            "month": month,
        })[FEATURES]
        p = np.maximum(0, model.predict(X))
        preds.append(np.round(p))
        hist.append(p)
    return np.array(preds)   # horizon x neighbourhoods


def main():
    monthly = pd.read_csv(DATA, parse_dates=["OCC_DATE"])
    wide = monthly.pivot(index="OCC_DATE", columns="NEIGHBOURHOOD_158", values="crime_count").sort_index()
    months = wide.index
    last = months.max()
    origins = [m for m in months if m >= pd.Timestamp(FIRST_ORIGIN) and m + pd.DateOffset(months=HORIZON) <= last]
    print(f"{len(origins)} origins, {origins[0]:%b %Y} to {origins[-1]:%b %Y}")

    rows = []
    for origin in origins:
        train_wide = wide.loc[:origin]
        train = build_training_rows(train_wide)
        model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=2,
                                          min_samples_leaf=5, loss="huber", random_state=42)
        model.fit(train[FEATURES], train["crime_count"])
        preds = recursive_forecast(model, train_wide.values, origin)
        mean12 = train_wide.iloc[-12:].mean().values
        mean3 = train_wide.iloc[-3:].mean().values
        for h in range(1, HORIZON + 1):
            target = origin + pd.DateOffset(months=h)
            actual = wide.loc[target].values
            seasonal = wide.loc[target - pd.DateOffset(years=1)].values
            for i, hood in enumerate(wide.columns):
                rows.append((origin, h, target, hood, actual[i], preds[h - 1][i],
                             seasonal[i], mean12[i], mean3[i]))
    res = pd.DataFrame(rows, columns=["origin", "horizon", "target_month", "NEIGHBOURHOOD_158",
                                      "actual", "model", "seasonal_naive", "mean_12m", "mean_3m"])
    res.to_csv(OUT, index=False)

    def metrics(g):
        out = {}
        for name in ["model", "seasonal_naive", "mean_12m", "mean_3m"]:
            err = g[name] - g["actual"]
            out[f"{name}_MAE"] = err.abs().mean()
            out[f"{name}_RMSE"] = np.sqrt((err ** 2).mean())
        out["model_bias"] = (g["model"] - g["actual"]).mean()
        return pd.Series(out)

    by_h = res.groupby("horizon").apply(metrics, include_groups=False).round(3)
    best_baseline = by_h[["seasonal_naive_MAE", "mean_12m_MAE", "mean_3m_MAE"]].min(axis=1)
    by_h["model_vs_best_baseline_%"] = (100 * (by_h["model_MAE"] / best_baseline - 1)).round(1)
    print("\nError by forecast horizon (all neighbourhoods). Negative % = model beats the best simple baseline:")
    print(by_h[["model_MAE", "seasonal_naive_MAE", "mean_12m_MAE", "mean_3m_MAE",
                "model_vs_best_baseline_%", "model_RMSE", "model_bias"]])

    # Spread of errors, for prediction intervals
    res["error"] = res["actual"] - res["model"]
    q = res.groupby("horizon")["error"].quantile([0.1, 0.9]).unstack().round(2)
    print("\n80% of actual values fall within this range around the forecast (actual - forecast):")
    print(q)

    # City-wide totals
    city = res.groupby(["origin", "horizon", "target_month"])[["actual", "model"]].sum().reset_index()
    city["abs_pct_err"] = (city["model"] - city["actual"]).abs() / city["actual"] * 100
    print("\nCity-wide total, mean absolute % error by horizon:")
    print(city.groupby("horizon")["abs_pct_err"].mean().round(2))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()