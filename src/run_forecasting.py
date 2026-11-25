
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_neighbourhood_crime.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "neighbourhood_crime_model.pkl"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

FORECAST_MONTHS = 6

def main():

    print("Starting Toronto neighbourhood crime forecasting...")

    # Load historical data
    monthly_crime = pd.read_csv(
        DATA_PATH,
        parse_dates=["OCC_DATE"]
    )

    print("Historical records loaded:", len(monthly_crime))

    # Load trained model
    model = joblib.load(MODEL_PATH)

    print("Trained model loaded successfully.")

    # Generate forecasts
    forecast_results = []

    for neighbourhood, group in monthly_crime.groupby("NEIGHBOURHOOD_158"):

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

    # Convert predictions into a DataFrame
    forecasts = pd.DataFrame(forecast_results)

    # Create neighbourhood summary
    forecast_summary = (
        forecasts
        .groupby("NEIGHBOURHOOD_158")
        .agg(
            Six_Month_Total=("Predicted_Crime_Count", "sum"),
            Monthly_Average=("Predicted_Crime_Count", "mean")
        )
        .sort_values("Six_Month_Total", ascending=False)
    )

    # Export results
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
    print("Neighbourhoods:", forecasts["NEIGHBOURHOOD_158"].nunique())
    print("Forecast period:",
          forecasts["OCC_DATE"].min(),
          "to",
          forecasts["OCC_DATE"].max())

    print("\nTop 10 neighbourhoods:")
    print(forecast_summary.head(10))


if __name__ == "__main__":
    main()
