
import requests
import pandas as pd
from pathlib import Path

API_URL = (
    "https://services.arcgis.com/S9th0jAJ7bqgIRjw/"
    "arcgis/rest/services/Major_Crime_Indicators_Open_Data/"
    "FeatureServer/0/query"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "monthly_neighbourhood_crime.csv"
)

BATCH_SIZE = 1000


def main():
    print("Starting Toronto crime data refresh...")

    # Download records using offset-based pagination.
    records = []
    offset = 0

    while True:
        response = requests.get(
            API_URL,
            params={
                "where": "1=1",
                "outFields": (
                    "EVENT_UNIQUE_ID,OCC_DATE,NEIGHBOURHOOD_158"
                ),
                "returnGeometry": "false",
                "resultOffset": offset,
                "resultRecordCount": BATCH_SIZE,
                "orderByFields": "OBJECTID ASC",
                "f": "json"
            },
            timeout=120
        )

        response.raise_for_status()
        batch_result = response.json()

        if "error" in batch_result:
            raise RuntimeError(batch_result["error"])

        batch = batch_result.get("features", [])

        if not batch:
            break

        records.extend(
            feature["attributes"] for feature in batch
        )

        offset += len(batch)
        print("Downloaded:", len(records))

    print("Total downloaded:", len(records))

    crime_df = pd.DataFrame(records)

    if crime_df.empty:
        raise RuntimeError("No crime records downloaded.")

    # Convert ArcGIS timestamps to Toronto local dates.
    crime_df["OCC_DATE"] = (
        pd.to_datetime(crime_df["OCC_DATE"], unit="ms", utc=True)
        .dt.tz_convert("America/Toronto")
        .dt.tz_localize(None)
    )

    # Apply the existing project filters.
    crime_df = crime_df[
        (crime_df["OCC_DATE"] >= "2014-01-01")
        & (crime_df["NEIGHBOURHOOD_158"] != "NSA")
        & crime_df["EVENT_UNIQUE_ID"].notna()
    ].copy()

    print("Filtered records:", len(crime_df))
    print(
        "Neighbourhoods:",
        crime_df["NEIGHBOURHOOD_158"].nunique()
    )

    # Aggregate distinct events by month and neighbourhood.
    monthly_crime = (
        crime_df
        .groupby([
            pd.Grouper(key="OCC_DATE", freq="MS"),
            "NEIGHBOURHOOD_158"
        ])["EVENT_UNIQUE_ID"]
        .nunique()
        .reset_index(name="crime_count")
    )

    # Build a complete month-neighbourhood panel.
    months = pd.date_range(
        start="2014-01-01",
        end=monthly_crime["OCC_DATE"].max(),
        freq="MS"
    )

    neighbourhoods = sorted(
        monthly_crime["NEIGHBOURHOOD_158"].unique()
    )

    complete_index = pd.MultiIndex.from_product(
        [months, neighbourhoods],
        names=["OCC_DATE", "NEIGHBOURHOOD_158"]
    )

    monthly_crime = (
        monthly_crime
        .set_index(["OCC_DATE", "NEIGHBOURHOOD_158"])
        .reindex(complete_index, fill_value=0)
        .reset_index()
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    monthly_crime.to_csv(OUTPUT_PATH, index=False)

    print("\nData refresh completed.")
    print("Monthly records:", len(monthly_crime))
    print("Neighbourhoods:", len(neighbourhoods))
    print("Latest month:", monthly_crime["OCC_DATE"].max())
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
