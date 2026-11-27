
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "monthly_neighbourhood_crime.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "models"
    / "neighbourhood_crime_model.pkl"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

FORECAST_MONTHS = 6

FEATURES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_12",
    "rolling_mean_3",
    "rolling_mean_12",
    "month"
]


def main():

    print("Starting Toronto neighbourhood crime forecasting...")

    # 1. Load refreshed historical data
    monthly_crime = pd.read_csv(
        DATA_PATH,
        parse_dates=["OCC_DATE"]
    )

    monthly_crime = monthly_crime.sort_values(
        ["NEIGHBOURHOOD_158", "OCC_DATE"]
    ).copy()

    print("Historical records loaded:", len(monthly_crime))

    # 2. Create model features
    grouped = monthly_crime.groupby("NEIGHBOURHOOD_158")["crime_count"]

    monthly_crime["lag_1"] = grouped.shift(1)
    monthly_crime["lag_2"] = grouped.shift(2)
    monthly_crime["lag_3"] = grouped.shift(3)
    monthly_crime["lag_12"] = grouped.shift(12)

    monthly_crime["rolling_mean_3"] = (
        monthly_crime.groupby("NEIGHBOURHOOD_158")["crime_count"]
        .transform(lambda x: x.shift(1).rolling(3).mean())
    )

    monthly_crime["rolling_mean_12"] = (
        monthly_crime.groupby("NEIGHBOURHOOD_158")["crime_count"]
        .transform(lambda x: x.shift(1).rolling(12).mean())
    )

    monthly_crime["month"] = monthly_crime["OCC_DATE"].dt.month

    model_data = monthly_crime.dropna().copy()

    print("Training records:", len(model_data))

    # 3. Train the selected Gradient Boosting model
    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=5,
        loss="huber",
        random_state=42
    )

    model.fit(
        model_data[FEATURES],
        model_data["crime_count"]
    )

    print("Model retrained successfully.")

    # 4. Save the updated model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("Updated model saved:", MODEL_PATH)

    # 5. Generate six-month forecasts
    forecast_results = []

    for neighbourhood, group in monthly_crime.groupby(
        "NEIGHBOURHOOD_158"
    ):

        group = group.sort_values("OCC_DATE")

        history = list(group["crime_count"].values)
        last_date = group["OCC_DATE"].max()

        for month_offset in range(1, FORECAST_MONTHS + 1):

            forecast_date = last_date + pd.DateOffset(
                months=month_offset
            )

            input_features = pd.DataFrame([{
                "lag_1": history[-1],
                "lag_2": history[-2],
                "lag_3": history[-3],
                "lag_12": history[-12],
                "rolling_mean_3": np.mean(history[-3:]),
                "rolling_mean_12": np.mean(history[-12:]),
                "month": forecast_date.month
            }])

            prediction = model.predict(input_features)[0]
            prediction = max(0, prediction)

            forecast_results.append({
                "OCC_DATE": forecast_date,
                "NEIGHBOURHOOD_158": neighbourhood,
                "Predicted_Crime_Count": round(prediction)
            })

            history.append(prediction)

    # 6. Create forecast DataFrame
    forecasts = pd.DataFrame(forecast_results)

    # 7. Create neighbourhood summary
    forecast_summary = (
        forecasts
        .groupby("NEIGHBOURHOOD_158")
        .agg(
            Six_Month_Total=("Predicted_Crime_Count", "sum"),
            Monthly_Average=("Predicted_Crime_Count", "mean")
        )
        .sort_values("Six_Month_Total", ascending=False)
    )

    # 8. Export forecasts
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    forecasts.to_csv(
        OUTPUT_DIR / "neighbourhood_crime_forecasts.csv",
        index=False
    )

    forecast_summary.to_csv(
        OUTPUT_DIR / "neighbourhood_crime_forecast_summary.csv"
    )

    print("\nForecasting completed successfully.")
    print("Total predictions:", len(forecasts))
    print(
        "Neighbourhoods:",
        forecasts["NEIGHBOURHOOD_158"].nunique()
    )

    print(
        "Forecast period:",
        forecasts["OCC_DATE"].min(),
        "to",
        forecasts["OCC_DATE"].max()
    )

    print("\nTop 10 neighbourhoods:")
    print(forecast_summary.head(10))


if __name__ == "__main__":
    main()
