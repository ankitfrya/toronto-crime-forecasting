
from fastapi import FastAPI, HTTPException
from pathlib import Path
import pandas as pd

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Forecast files
FORECAST_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "neighbourhood_crime_forecasts.csv"
)

SUMMARY_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "neighbourhood_crime_forecast_summary.csv"
)

# Initialize API
app = FastAPI(
    title="Toronto Crime Forecasting API",
    description="API for retrieving monthly crime forecasts across Toronto neighbourhoods.",
    version="1.0.0"
)


def load_forecasts():
    if not FORECAST_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Forecast data not found. Run the forecasting script first."
        )

    return pd.read_csv(FORECAST_PATH, parse_dates=["OCC_DATE"])


@app.get("/")
def home():
    return {
        "message": "Toronto Crime Forecasting API is running",
        "documentation": "/docs"
    }


@app.get("/neighbourhoods")
def get_neighbourhoods():
    forecasts = load_forecasts()

    neighbourhoods = sorted(
        forecasts["NEIGHBOURHOOD_158"].unique().tolist()
    )

    return {
        "total_neighbourhoods": len(neighbourhoods),
        "neighbourhoods": neighbourhoods
    }


@app.get("/forecast-summary")
def get_forecast_summary():
    if not SUMMARY_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Forecast summary not found. Run the forecasting script first."
        )

    summary = pd.read_csv(SUMMARY_PATH)

    return {
        "total_neighbourhoods": len(summary),
        "results": summary.to_dict(orient="records")
    }


@app.get("/forecast/{neighbourhood}")
def get_neighbourhood_forecast(neighbourhood: str):
    forecasts = load_forecasts()

    result = forecasts[
        forecasts["NEIGHBOURHOOD_158"].str.casefold()
        == neighbourhood.casefold()
    ]

    if result.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No forecast found for neighbourhood: {neighbourhood}"
        )

    result = result.sort_values("OCC_DATE")

    return {
        "neighbourhood": neighbourhood,
        "forecast_months": len(result),
        "forecasts": [
            {
                "month": row["OCC_DATE"].strftime("%Y-%m"),
                "predicted_crime_count": int(row["Predicted_Crime_Count"])
            }
            for _, row in result.iterrows()
        ]
    }
